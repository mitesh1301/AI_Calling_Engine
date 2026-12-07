"""Voice pipeline: chunking, turn detection, engine choice and the full voice WebSocket with fakes."""

import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mongomock_motor import AsyncMongoMockClient

from app.core import db as dbmod
from app.core.config import Settings
from app.main import create_app
from app.models.agent_profile import STTConfig, TTSConfig
from app.services.sessions import SessionManager
from app.voice import engines
from app.voice.audio import SAMPLE_RATE, float_to_pcm16, unpack_audio
from app.voice.engines import SpeechKit, SpeechUnavailable
from app.voice.text import SentenceChunker
from app.voice.vad import EnergyVAD, TurnDetector

from .fakes import FakeLLM, Reply

# ---------------------------------------------------------------------------- helpers


def tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32)


def frames(audio: np.ndarray, size: int = 320) -> list[bytes]:
    return [float_to_pcm16(audio[i : i + size]) for i in range(0, len(audio), size)]


class FakeSTT:
    name = "fake-stt"

    def __init__(self, texts: list[str]):
        self.texts = list(texts)
        self.heard: list[int] = []

    def transcribe(self, audio: np.ndarray, vocabulary: list[str] | None = None) -> str:
        self.heard.append(len(audio))
        return self.texts.pop(0) if self.texts else ""


class FakeTTS:
    name = "fake-tts"
    RATE = 8000

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize(self, text: str) -> tuple[bytes, int]:
        self.spoken.append(text)
        return float_to_pcm16(tone(0.2, 0.1)), self.RATE


# ---------------------------------------------------------------------------- units


def test_sentence_chunker_streams_sentences() -> None:
    c = SentenceChunker()
    out: list[str] = []
    for piece in [
        "Hi Rahul, this is ",
        "Priya from Acme. ",
        "I work with Dr. ",
        "Mehta. Is now ",
        "a good time?",
    ]:
        out += c.feed(piece)
    assert out == ["Hi Rahul, this is Priya from Acme.", "I work with Dr. Mehta."]
    assert c.flush() == ["Is now a good time?"]
    assert c.flush() == []
    long = SentenceChunker(soft_max=80)
    parts = long.feed(
        "So the way it works is quite simple, we refer your customers to our partner banks " * 2
    )
    assert parts and all(len(p) <= 80 for p in parts)
    assert SentenceChunker().feed("**Great** & thanks. ") == ["Great and thanks."]


def test_turn_detector_segments_utterances() -> None:
    det = TurnDetector(EnergyVAD(), end_silence_ms=500)
    events = det.feed(silence(0.5)) + det.feed(tone(0.6)) + det.feed(silence(0.7))
    assert [e.kind for e in events] == ["speech_start", "pause", "speech_end"]
    assert events[2].audio is not None and 0.7 < len(events[2].audio) / SAMPLE_RATE < 1.6
    assert events[2].same_as_pause  # only silence after the pause: the early transcript is valid

    resumed = TurnDetector(EnergyVAD(), end_silence_ms=500)
    ev = resumed.feed(silence(0.3)) + resumed.feed(tone(0.5)) + resumed.feed(silence(0.35))
    ev += resumed.feed(tone(0.4)) + resumed.feed(silence(0.7))
    # Talking again after a pause invalidates it; the second pause covers the whole utterance.
    assert [e.kind for e in ev] == ["speech_start", "pause", "pause", "speech_end"] and ev[-1].same_as_pause
    assert len(ev[2].audio) > len(ev[1].audio)

    noisy = TurnDetector(EnergyVAD(), end_silence_ms=500)  # speech right up to the end: no valid pause
    ev = noisy.feed(silence(0.3)) + noisy.feed(tone(0.5)) + noisy.feed(silence(0.35)) + noisy.feed(tone(0.2))
    ev += noisy.feed(silence(0.25)) + noisy.feed(tone(0.1)) + noisy.feed(silence(0.6))
    assert ev[-1].kind == "speech_end"

    blip = TurnDetector(EnergyVAD(), end_silence_ms=300)
    assert blip.feed(silence(0.3)) + blip.feed(tone(0.05)) + blip.feed(silence(0.5)) == []

    short = TurnDetector(EnergyVAD(), end_silence_ms=300, min_utterance_ms=300)
    ev = short.feed(silence(0.3)) + short.feed(tone(0.15)) + short.feed(silence(0.5))
    assert [e.kind for e in ev] == ["speech_start", "speech_end"] and ev[1].audio is None


def test_engine_choice_falls_back_and_explains(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(speech_profile="standard")
    have = {"moonshine": True, "faster_whisper": True, "piper": True, "kokoro": False, "macos": False}
    monkeypatch.setattr(engines, "installed", lambda p: have[p])
    c = engines.choose(STTConfig(), TTSConfig(voices={"piper": "en_GB-cori-medium"}), settings)
    assert (c.stt, c.stt_model, c.tts, c.voice) == (
        "faster_whisper",
        "small.en",
        "piper",
        "en_GB-cori-medium",
    )
    assert c.notes and "kokoro" in c.notes[0]

    low = Settings(speech_profile="low")
    assert (engines.choose(STTConfig(), TTSConfig(), low).stt_model) == "base"
    assert engines.choose(STTConfig(), TTSConfig(), low).stt == "moonshine"
    # A model name alone picks its engine.
    whisper = engines.choose(
        STTConfig(model="tiny.en"), TTSConfig(provider="piper", voice="en_US-amy-low"), low
    )
    assert (whisper.stt, whisper.stt_model, whisper.voice) == ("faster_whisper", "tiny.en", "en_US-amy-low")
    assert engines.choose(STTConfig(provider="faster_whisper"), TTSConfig(), low).stt_model == "base.en"
    with pytest.raises(SpeechUnavailable):
        engines.choose(STTConfig(provider="moonshine", model="small.en"), TTSConfig(), low)
    have["moonshine"] = False
    fallback = engines.choose(STTConfig(), TTSConfig(), low)
    assert (fallback.stt, fallback.stt_model) == (
        "faster_whisper",
        "base.en",
    ) and "moonshine" in fallback.notes[0]

    have["piper"] = False
    with pytest.raises(SpeechUnavailable):
        engines.choose(STTConfig(), TTSConfig(), settings)
    with pytest.raises(SpeechUnavailable):
        engines.choose(STTConfig(provider="nope"), TTSConfig(), settings)


# ---------------------------------------------------------------------------- voice socket


@pytest.fixture
def voice_app():
    dbmod.set_db(AsyncMongoMockClient()["test"])
    app = create_app(connect_db=False)
    llms: list[FakeLLM] = []
    stt = FakeSTT(["Yes, who is this?", "Okay, tell me more."])
    tts = FakeTTS()

    def llm_factory() -> FakeLLM:
        llms.append(
            FakeLLM(
                [
                    Reply(
                        "I'm Priya from Acme Payments. We help businesses like yours. Do you have a minute?"
                    ),
                    Reply("Sure. We offer referral partnerships."),
                ]
            )
        )
        return llms[-1]

    async def no_analysis(rec, profile) -> dict[str, Any]:
        return {"summary": "ok"}

    async def loader(stt_cfg, tts_cfg) -> SpeechKit:
        return SpeechKit(EnergyVAD(), stt, tts)

    app.state.sessions = SessionManager(dbmod.get_db, llm_factory=llm_factory, analyzer=no_analysis)
    app.state.speech_loader = loader
    with TestClient(app) as c:
        yield c, app, llms, stt, tts
    dbmod.set_db(None)


def recv(ws) -> tuple[str, Any]:
    m = ws.receive()
    if m.get("bytes") is not None:
        return "audio", unpack_audio(m["bytes"])
    if m.get("text") is not None:
        return "json", json.loads(m["text"])
    raise AssertionError(f"socket closed: {m}")


def recv_until(ws, pred, limit: int = 300) -> list[tuple[str, Any]]:
    seen = []
    for _ in range(limit):
        item = recv(ws)
        seen.append(item)
        if pred(item):
            return seen
    raise AssertionError(f"condition not met; got {seen}")


def is_json(kind: str):
    return lambda item: item[0] == "json" and item[1].get("type") == kind


def audio_count(seen) -> int:
    return sum(1 for k, _ in seen if k == "audio")


def start_voice_call(client: TestClient) -> str:
    r = client.post(
        "/api/sessions",
        json={"agent_id": "fintech-partnerships", "contact": {"first_name": "Rahul"}, "channel": "web_voice"},
    )
    assert r.status_code == 201
    return r.json()["call_id"]


def receive_opening(ws, tts: FakeTTS) -> int:
    """Read until the opening's audio has all arrived; returns the number of audio chunks."""
    seen = recv_until(ws, is_json("ready"))
    assert seen[0][1]["status"] == "loading" and seen[-1][1]["tts"] == "fake-tts"
    seen = recv_until(ws, is_json("agent_audio_end"))
    end = seen[-1][1]
    assert end["seq"] == 1 and end["chunks"] == audio_count(seen) > 0
    return end["chunks"]


def test_voice_call_turn_with_latency_metrics(voice_app) -> None:
    client, app, llms, stt, tts = voice_app
    call_id = start_voice_call(client)
    with client.websocket_connect(f"/api/sessions/{call_id}/voice") as ws:
        n = receive_opening(ws, tts)
        assert tts.spoken[0].startswith("Hi Rahul")
        ws.send_text(json.dumps({"type": "playback_done", "seq": 1, "chunks": n}))

        for f in frames(np.concatenate([tone(0.6), silence(1.0)])):
            ws.send_bytes(f)
        seen = recv_until(ws, is_json("turn_complete"))
        if not any(k == "audio" and v[0] == 2 for k, v in seen):  # speech can finish after the text
            seen += recv_until(ws, lambda i: i[0] == "audio" and i[1][0] == 2)
        types = [i[1]["type"] for i in seen if i[0] == "json"]
        assert types[:2] == ["vad", "vad"] and "caller_transcript" in types and "agent_delta" in types
        transcript = next(i[1] for i in seen if i[0] == "json" and i[1]["type"] == "caller_transcript")
        assert transcript["text"] == "Yes, who is this?"
        assert any(k == "audio" and v[0] == 2 for k, v in seen)  # reply audio uses sequence 2
        turn = next(i[1] for i in seen if i[0] == "json" and i[1]["type"] == "turn_complete")
        if turn["metrics"].get("voice_latency_ms") is None:  # audio started after the turn finished
            if not any(i[0] == "json" and i[1]["type"] == "turn_metrics" for i in seen):
                seen += recv_until(ws, is_json("turn_metrics"))
        ws.send_text(json.dumps({"type": "hangup"}))
        recv_until(ws, is_json("call_ended"))

    rec = client.get(f"/api/calls/{call_id}").json()
    assert rec["channel"] == "web_voice" and rec["state"]["end_reason"] == "caller_hung_up"
    agent_turn = [e for e in rec["transcript"] if e["speaker"] == "agent" and e.get("metrics")][0]
    assert (
        agent_turn["metrics"]["stt_ms"] is not None and agent_turn["metrics"]["voice_latency_ms"] is not None
    )
    assert stt.heard and stt.heard[0] > SAMPLE_RATE * 0.6  # the utterance audio reached speech-to-text


def test_caller_can_interrupt_the_agent(voice_app) -> None:
    client, app, llms, stt, tts = voice_app
    call_id = start_voice_call(client)
    with client.websocket_connect(f"/api/sessions/{call_id}/voice") as ws:
        receive_opening(ws, tts)  # no playback_done: the opening is still "playing"
        for f in frames(tone(0.6)):
            ws.send_bytes(f)
        seen = recv_until(ws, is_json("interrupt"))
        assert seen[-1][1]["heard"].startswith("Hi Rahul")
        for f in frames(silence(1.0)):
            ws.send_bytes(f)
        recv_until(ws, is_json("turn_complete"))
        ws.send_text(json.dumps({"type": "hangup"}))
        recv_until(ws, is_json("call_ended"))

    notes = [m["content"] for m in llms[0].requests[0].messages if m.get("role") == "system"]
    assert notes and "interrupted you" in notes[-1]
    rec = client.get(f"/api/calls/{call_id}").json()
    assert any(e["text"] == "Caller interrupted the agent" for e in rec["transcript"])


def test_silence_check_in_then_end(voice_app) -> None:
    client, app, llms, stt, tts = voice_app
    call_id = start_voice_call(client)
    app.state.sessions.get(call_id).profile.call_rules.silence_timeout_s = 0.3
    with client.websocket_connect(f"/api/sessions/{call_id}/voice") as ws:
        n = receive_opening(ws, tts)
        ws.send_text(json.dumps({"type": "playback_done", "seq": 1, "chunks": n}))
        seen = recv_until(ws, lambda i: i[0] == "audio" and i[1][0] == 2)
        line = next(i[1] for i in seen if i[0] == "json" and i[1]["type"] == "agent_line")
        assert line["text"] == "Sorry, are you still there?"
        ws.send_text(json.dumps({"type": "playback_done", "seq": 2, "chunks": 1}))
        seen = recv_until(ws, lambda i: i[0] == "audio" and i[1][0] == 3)
        chunks = audio_count([s for s in seen if s[0] == "audio" and s[1][0] == 3])
        while audio_count([s for s in seen if s[0] == "audio" and s[1][0] == 3]) < len(tts.spoken) - n - 1:
            seen.append(recv(ws))
        chunks = audio_count([s for s in seen if s[0] == "audio" and s[1][0] == 3])
        ws.send_text(json.dumps({"type": "playback_done", "seq": 3, "chunks": chunks}))
        ended = recv_until(ws, is_json("call_ended"))[-1][1]
        assert ended["reason"] == "no_response"
    rec = client.get(f"/api/calls/{call_id}").json()
    assert rec["status"] == "completed" and rec["state"]["end_reason"] == "no_response"
