"""Time the local speech engines on this machine: `make bench-speech` (or python -m app.voice.bench).

Synthesises a typical caller sentence, then measures:
  text-to-speech  time to produce the first sentence (what the caller waits for)
  speech-to-text  time to transcribe a ~5 second utterance, per provider:model
  VAD             cost per 32 ms audio frame
and prints which settings keep the agent's reply under about 1.5 seconds on top of Claude's time.
"""

import argparse
import statistics
import sys
import time

import numpy as np

from app.core.config import get_settings
from app.voice import engines
from app.voice.audio import SAMPLE_RATE
from app.voice.vad import FRAME, create_vad

CALLER = "Yes, this is Rahul. We use a payment gateway already, so what exactly are you offering?"
AGENT = "Thanks Rahul. We partner with businesses like yours to refer customers, and you earn a commission."


def _resample(pcm: bytes, rate: int) -> np.ndarray:
    a = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    n = int(len(a) * SAMPLE_RATE / rate)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)


def _median_ms(fn, runs: int) -> tuple[float, object]:
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times), out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--stt",
        default="moonshine:tiny,moonshine:base,faster_whisper:tiny.en,faster_whisper:base.en",
        help="comma-separated provider:model (engines that are not installed are skipped)",
    )
    ap.add_argument(
        "--tts",
        default="piper:en_US-lessac-low,piper:en_US-lessac-medium,kokoro:af_heart,macos:Samantha",
        help="comma-separated provider:voice (engines that are not installed are skipped)",
    )
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    settings = get_settings()
    print(f"Speech profile: {settings.speech_profile}   models folder: {settings.models_dir}\n")

    print("Text-to-speech (first sentence of an agent reply)")
    caller_audio = None
    for spec in args.tts.split(","):
        provider, voice = spec.split(":", 1)
        if not engines.installed(provider):
            print(f"  {spec:32} not installed, skipped")
            continue
        try:
            t = time.perf_counter()
            tts = engines.load_tts(provider, voice, 1.0, settings)
            load_s = time.perf_counter() - t
            ms, (pcm, rate) = _median_ms(lambda tts=tts: tts.synthesize(AGENT), args.runs)  # type: ignore[misc]
            audio_s = len(pcm) / 2 / rate
            verdict = "good" if ms < 400 else "ok" if ms < 800 else "slow"
            print(f"  {spec:32} {ms:6.0f} ms for {audio_s:.1f}s of speech  (load {load_s:.1f}s)  {verdict}")
            if caller_audio is None:
                cpcm, crate = tts.synthesize(CALLER)
                caller_audio = _resample(cpcm, crate)
        except Exception as e:
            print(f"  {spec:32} failed: {type(e).__name__}: {e}")

    if caller_audio is None:
        print("\nNo text-to-speech engine worked, so there is no test audio for speech-to-text.")
        return 1

    utt_s = len(caller_audio) / SAMPLE_RATE
    print(f"\nSpeech-to-text ({utt_s:.1f}s caller utterance)")
    for spec in args.stt.split(","):
        provider, model = spec.split(":", 1)
        if not engines.installed(provider):
            print(f"  {spec:28} not installed, skipped (pip install -r requirements-voice.txt)")
            continue
        try:
            t = time.perf_counter()
            stt = engines.load_stt(provider, model, settings)
            load_s = time.perf_counter() - t
            ms, text = _median_ms(lambda stt=stt: stt.transcribe(caller_audio), args.runs)  # type: ignore[misc]
            verdict = "good" if ms < 600 else "ok" if ms < 1200 else "slow"
            print(f"  {spec:28} {ms:6.0f} ms  (load {load_s:.1f}s)  {verdict}   heard: {text!r}")
        except Exception as e:
            print(f"  {spec:28} failed: {type(e).__name__}: {e}")

    vad = create_vad()
    frames = caller_audio[: len(caller_audio) // FRAME * FRAME].reshape(-1, FRAME)
    t = time.perf_counter()
    for f in frames:
        vad(f)
    per = (time.perf_counter() - t) * 1000 / max(1, len(frames))
    print(f"\nVoice activity detection ({vad.name}): {per:.2f} ms per 32 ms frame")
    print(
        "\nPick the fastest speech-to-text model whose transcript is right, and set it per agent "
        "(stt.provider and stt.model) or change SPEECH_PROFILE in .env. The agent's reply delay is roughly: "
        "end-of-turn pause (call_rules.end_of_turn_silence_ms) + speech-to-text + Claude's first "
        "sentence + text-to-speech. Speech-to-text starts during the pause, so up to about 0.4 s of it "
        "is hidden."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
