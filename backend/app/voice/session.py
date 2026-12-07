"""The live voice call loop: browser audio in, agent audio out, around one ConversationEngine.

Four tasks run per call:
  receiver     caller audio -> turn detector (speech start / end), plus control messages
  turn worker  utterance -> speech-to-text -> engine turn (streams agent text into sentences)
  speaker      sentences -> text-to-speech -> audio frames to the browser
  watchdog     silence handling (check in, then end the call)

Barge-in: when the caller talks over the agent, the browser is told to stop playback, queued speech
is dropped, and the engine is told which part of its reply the caller actually heard.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from app.models.call import TurnMetrics
from app.services.sessions import LiveSession, SessionManager, SessionNotFound
from app.voice.audio import duration_s, pack_audio, pcm16_to_float
from app.voice.stt import STT
from app.voice.text import SentenceChunker, clean_for_speech
from app.voice.tts import TTS
from app.voice.vad import VAD, TurnDetector

log = logging.getLogger(__name__)

CHUNK_S = 0.5  # agent audio is sent in pieces of this length
BARGE_IN_MS = 300  # caller speech needed to interrupt the agent
END_GRACE_S = 4.0  # after the last audio should have finished, end the call anyway


@dataclass
class Utterance:
    ended_at: float
    audio: np.ndarray | None = None
    text: str | None = None
    typed: bool = False
    early: "asyncio.Future[str] | None" = None  # transcript started during the caller's pause


@dataclass
class Reply:
    """One stretch of agent speech (a reply, the opening, a check-in), identified by `seq`."""

    seq: int
    started_at: float
    sentences: list[str] = field(default_factory=list)  # in the order they were spoken
    offsets: list[float] = field(default_factory=list)  # start of each sentence within the audio
    audio_s: float = 0.0
    chunks_sent: int = 0
    chunks_played: int = 0
    pending: int = 0  # sentences queued or being synthesised
    text_done: bool = False
    first_text_at: float | None = None
    first_audio_at: float | None = None
    caller_ended_at: float | None = None
    metrics: TurnMetrics | None = None
    stt_ms: float | None = None
    end_announced: bool = False  # "agent_audio_end" has been sent

    @property
    def finished_sending(self) -> bool:
        return self.text_done and self.pending == 0

    @property
    def played(self) -> bool:
        return self.finished_sending and self.chunks_played >= self.chunks_sent

    def heard(self, now: float) -> str:
        if self.first_audio_at is None:
            return ""
        elapsed = now - self.first_audio_at
        return " ".join(s for s, off in zip(self.sentences, self.offsets, strict=True) if off < elapsed)


class VoiceCall:
    def __init__(
        self,
        ws: WebSocket,
        mgr: SessionManager,
        session: LiveSession,
        *,
        vad: VAD,
        stt: STT,
        tts: TTS,
        clock: Callable[[], float] = time.perf_counter,
        barge_in_ms: int = BARGE_IN_MS,
    ):
        self.ws = ws
        self.mgr = mgr
        self.session = session
        self.engine = session.engine
        self.stt = stt
        self.tts = tts
        self.clock = clock
        rules = session.profile.call_rules
        self.detector = TurnDetector(vad, end_silence_ms=rules.end_of_turn_silence_ms)
        self.allow_interruptions = rules.allow_interruptions
        self.silence_timeout_s = float(rules.silence_timeout_s)
        self.barge_in_ms = barge_in_ms
        # Help speech-to-text with names it will hear: the agent's terms plus this contact's details.
        self.vocabulary = list(session.profile.stt.custom_vocabulary) + [
            v for v in session.engine.contact.values() if v and len(v) <= 60
        ]
        self.early: asyncio.Future[str] | None = None

        self.utterances: asyncio.Queue[Utterance] = asyncio.Queue()
        self.speech_q: asyncio.Queue[tuple[Reply, str]] = asyncio.Queue()
        self.replies: dict[int, Reply] = {}
        self.seq = 0
        self.busy = False  # a caller turn is being transcribed or answered
        self.carry = ""  # caller words held back because they kept talking
        self.ignore_utterance = False  # caller spoke over the agent with interruptions off
        self.barged = False
        self.prompted_silence = False
        self.idle_since = clock()
        self.ending = False
        self.done = asyncio.Event()
        self._send_lock = asyncio.Lock()

    # ------------------------------------------------------------------ sending
    async def send(self, msg: dict[str, Any]) -> None:
        async with self._send_lock:
            await self.ws.send_json(msg)

    async def send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)

    # ------------------------------------------------------------------ state
    @property
    def current(self) -> Reply | None:
        return self.replies.get(self.seq)

    def agent_speaking(self) -> bool:
        """The current reply is being generated, synthesised or played: the caller would talk over it."""
        r = self.current
        return r is not None and not r.played

    def agent_active(self) -> bool:
        """The agent is thinking, synthesising or its audio is still playing in the browser."""
        r = self.current
        return self.busy or (r is not None and not r.played)

    def new_reply(self, caller_ended_at: float | None = None) -> Reply:
        self.seq += 1
        reply = Reply(self.seq, self.clock(), caller_ended_at=caller_ended_at)
        self.replies = {self.seq: reply}  # older replies are finished or abandoned
        return reply

    def queue_sentence(self, reply: Reply, sentence: str) -> None:
        if reply.seq != self.seq or not sentence:
            return
        if reply.first_text_at is None:
            reply.first_text_at = self.clock()
        reply.pending += 1
        self.speech_q.put_nowait((reply, sentence))

    async def say(self, text: str, *, end_after: bool = False) -> Reply:
        """Speak a fixed line (opening, check-in, goodbye)."""
        reply = self.new_reply()
        chunker = SentenceChunker()
        for s in chunker.feed(text + " ") + chunker.flush():
            self.queue_sentence(reply, s)
        reply.text_done = True
        if end_after:
            self.ending = True
        await self.check_played(reply)
        return reply

    async def check_played(self, reply: Reply) -> None:
        if reply.seq != self.seq:
            return
        if reply.finished_sending and not reply.end_announced:
            # Tells the browser how many chunks make up this reply, so it can confirm playing all of it.
            reply.end_announced = True
            await self.send({"type": "agent_audio_end", "seq": reply.seq, "chunks": reply.chunks_sent})
        if not reply.played:
            return
        self.idle_since = self.clock()
        if self.ending and not self.done.is_set():
            await self.finish(self.engine.state.end_reason)

    # ------------------------------------------------------------------ lifecycle
    async def run(self, opening: str | None) -> None:
        tasks = [
            asyncio.create_task(self.receiver(), name="receiver"),
            asyncio.create_task(self.turn_worker(), name="turns"),
            asyncio.create_task(self.speaker(), name="speaker"),
            asyncio.create_task(self.watchdog(), name="watchdog"),
        ]
        if opening:
            await self.say(opening)
        try:
            await self.done.wait()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.mgr.save(self.session)

    async def finish(self, reason: str | None) -> None:
        if self.done.is_set():
            return
        await self.mgr.end_if_ended(self.session)
        try:
            await self.send({"type": "call_ended", "reason": reason})
        except Exception:  # browser already gone
            pass
        self.done.set()

    # ------------------------------------------------------------------ receiver
    async def receiver(self) -> None:
        try:
            while not self.done.is_set():
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(msg.get("code", 1000))
                if msg.get("bytes") is not None:
                    await self.on_audio(msg["bytes"])
                elif msg.get("text") is not None:
                    await self.on_control(json.loads(msg["text"]))
        except WebSocketDisconnect:
            await self.hangup()
            self.done.set()

    async def hangup(self) -> None:
        if self.engine.ended:
            return
        try:
            await self.mgr.hangup(self.session.id)
        except SessionNotFound:
            pass

    async def on_audio(self, data: bytes) -> None:
        if self.ending or len(data) < 2:
            return
        for ev in self.detector.feed(pcm16_to_float(data[: len(data) // 2 * 2])):
            if ev.kind == "speech_start":
                self.barged = False
                self.prompted_silence = False
                self.ignore_utterance = self.agent_speaking() and not self.allow_interruptions
                await self.send({"type": "vad", "speaking": True})
            elif ev.kind == "pause":
                if not self.ignore_utterance and ev.audio is not None:
                    # Start speech-to-text now; if the caller stays quiet, the result is ready sooner.
                    self.early = asyncio.ensure_future(
                        asyncio.to_thread(self.stt.transcribe, ev.audio, self.vocabulary)
                    )
            elif ev.kind == "speech_end":
                await self.send({"type": "vad", "speaking": False})
                self.idle_since = self.clock()
                early, self.early = (self.early if ev.same_as_pause else None), None
                if ev.audio is not None and not self.ignore_utterance:
                    self.utterances.put_nowait(Utterance(self.clock(), audio=ev.audio, early=early))
                elif self.carry and not self.busy and self.utterances.empty():
                    # Held-back words, and the "more speech" was only noise: answer them now.
                    self.utterances.put_nowait(Utterance(self.clock(), text=""))
                self.ignore_utterance = False
        if (
            self.allow_interruptions
            and self.detector.in_speech
            and not self.barged
            and self.detector.speech_ms >= self.barge_in_ms
            and self.agent_speaking()
        ):
            await self.barge_in()

    async def barge_in(self) -> None:
        self.barged = True
        reply = self.current
        if reply is not None and not reply.played:
            heard = reply.heard(self.clock())
            # Abandon the rest of this reply: a new sequence number makes queued speech stale.
            self.new_reply().text_done = True
            self.engine.note_interruption(heard)
            await self.send({"type": "interrupt", "heard": heard})

    async def on_control(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "playback_done":
            reply = self.replies.get(int(msg.get("seq", -1)))
            if reply is not None:
                reply.chunks_played = max(reply.chunks_played, int(msg.get("chunks", 0)))
                await self.check_played(reply)
        elif kind == "caller_text":
            text = str(msg.get("text", "")).strip()
            if text and not self.ending:
                if self.agent_speaking() and self.allow_interruptions:
                    await self.barge_in()
                self.prompted_silence = False
                self.utterances.put_nowait(Utterance(self.clock(), text=text, typed=True))
        elif kind == "hangup":
            await self.hangup()
            await self.finish(self.engine.state.end_reason or "caller_hung_up")

    # ------------------------------------------------------------------ turns
    async def turn_worker(self) -> None:
        while True:
            utt = await self.utterances.get()
            if self.engine.ended or self.ending:
                continue
            self.busy = True
            try:
                await self.handle_utterance(utt)
            except Exception as e:
                log.exception("voice turn failed on call %s", self.session.id)
                from app.api.sessions import _error_message

                await self.send({"type": "error", "message": _error_message(e)})
            finally:
                self.busy = False
                self.idle_since = self.clock()
                if self.current is not None:
                    await self.check_played(self.current)

    async def handle_utterance(self, utt: Utterance) -> None:
        stt_ms = None
        text = utt.text
        if text is None and utt.audio is not None:
            await self.send({"type": "status", "status": "transcribing"})
            if utt.early is not None:
                text = await utt.early
            else:
                text = await asyncio.to_thread(self.stt.transcribe, utt.audio, self.vocabulary)
            # Measured from the end of the caller's turn: early transcription can make this near 0.
            stt_ms = (self.clock() - utt.ended_at) * 1000
        if self.carry:
            text, self.carry = f"{self.carry} {text or ''}".strip(), ""
        if not text:
            await self.send({"type": "status", "status": "listening"})
            return
        if utt.audio is not None and (self.detector.in_speech or not self.utterances.empty()):
            # The caller paused, then kept talking: answer once they have finished.
            self.carry = text
            return
        await self.send({"type": "caller_transcript", "text": text, "typed": utt.typed})
        await self.send({"type": "status", "status": "thinking"})

        reply = self.new_reply(caller_ended_at=utt.ended_at)
        reply.stt_ms = stt_ms
        chunker = SentenceChunker()

        async def emit(event: dict[str, Any]) -> None:
            if event.get("type") == "agent_delta":
                for s in chunker.feed(event["text"]):
                    self.queue_sentence(reply, s)
            await self.send(event)

        result = await self.mgr.caller_turn(self.session.id, text, emit)
        for s in chunker.flush():
            self.queue_sentence(reply, s)
        reply.text_done = True
        reply.metrics = self._last_agent_metrics()
        self.apply_voice_metrics(reply)
        await self.send({"type": "turn_complete", **result, "metrics": _dump(reply.metrics, result)})
        if result["ended"]:
            self.ending = True
        await self.check_played(reply)

    def _last_agent_metrics(self) -> TurnMetrics | None:
        for entry in reversed(self.engine.transcript):
            if entry.speaker == "agent":
                return entry.metrics
        return None

    def apply_voice_metrics(self, reply: Reply) -> bool:
        m = reply.metrics
        if m is None or reply.first_audio_at is None:
            return False
        m.stt_ms = round(reply.stt_ms, 1) if reply.stt_ms is not None else None
        if reply.first_text_at is not None:
            m.tts_first_audio_ms = round((reply.first_audio_at - reply.first_text_at) * 1000, 1)
        if reply.caller_ended_at is not None:
            m.voice_latency_ms = round((reply.first_audio_at - reply.caller_ended_at) * 1000, 1)
        return True

    # ------------------------------------------------------------------ speaking
    async def speaker(self) -> None:
        while True:
            reply, sentence = await self.speech_q.get()
            try:
                if reply.seq != self.seq:
                    continue
                pcm, rate = await asyncio.to_thread(self.tts.synthesize, clean_for_speech(sentence))
                if reply.seq != self.seq or not pcm:
                    continue
                await self.send_audio(reply, sentence, pcm, rate)
            except Exception as e:
                log.exception("speech synthesis failed")
                await self.send({"type": "error", "message": f"Text-to-speech failed: {e}"})
            finally:
                reply.pending -= 1
                await self.check_played(reply)

    async def send_audio(self, reply: Reply, sentence: str, pcm: bytes, rate: int) -> None:
        first = reply.first_audio_at is None
        if first:
            reply.first_audio_at = self.clock()
            await self.send({"type": "agent_audio_start", "seq": reply.seq})
            if self.apply_voice_metrics(reply) and reply.metrics is not None:
                await self.send({"type": "turn_metrics", "metrics": reply.metrics.model_dump()})
        reply.sentences.append(sentence)
        reply.offsets.append(reply.audio_s)
        reply.audio_s += duration_s(pcm, rate)
        step = int(rate * CHUNK_S) * 2
        for i in range(0, len(pcm), step):
            if reply.seq != self.seq:
                return
            await self.send_bytes(pack_audio(reply.seq, rate, pcm[i : i + step]))
            reply.chunks_sent += 1

    # ------------------------------------------------------------------ silence
    async def watchdog(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            now = self.clock()
            reply = self.current
            if self.ending:
                # Safety net: end even if the browser never confirms playback.
                if reply is not None and reply.finished_sending and reply.first_audio_at is not None:
                    if now - reply.first_audio_at > reply.audio_s + END_GRACE_S:
                        await self.finish(self.engine.state.end_reason)
                elif reply is not None and reply.finished_sending and reply.chunks_sent == 0:
                    await self.finish(self.engine.state.end_reason)
                continue
            if self.engine.ended:
                continue
            if self.agent_active() or self.detector.in_speech or not self.utterances.empty():
                continue
            if now - self.idle_since < self.silence_timeout_s:
                continue
            if not self.prompted_silence:
                self.prompted_silence = True
                line = self.engine.silence_prompt()
                await self.send({"type": "agent_line", "text": line})
                await self.say(line)
            else:
                line = self.engine.end_for_silence()
                await self.send({"type": "agent_line", "text": line})
                await self.say(line, end_after=True)


def _dump(metrics: TurnMetrics | None, result: dict[str, Any]) -> dict[str, Any]:
    return metrics.model_dump() if metrics is not None else result.get("metrics", {})
