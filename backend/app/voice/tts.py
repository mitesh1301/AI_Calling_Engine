"""Text-to-speech engines. Each turns one sentence into 16-bit mono PCM at its own sample rate."""

import logging
import os
import re
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class TTS(Protocol):
    name: str

    def synthesize(self, text: str) -> tuple[bytes, int]:
        """Blocking; call through asyncio.to_thread. Returns (pcm16 bytes, sample rate)."""
        ...


def piper_voice_file(voice: str) -> str:
    """Path of a Piper voice inside the rhasspy/piper-voices repository, e.g. en_US-lessac-medium."""
    m = re.fullmatch(r"(([a-z]{2,3})_[A-Z]{2})-([A-Za-z0-9_]+)-(x_low|low|medium|high)", voice)
    if not m:
        raise ValueError(f"Piper voice names look like en_US-lessac-medium, got '{voice}'")
    lang_code, family, name, quality = m.groups()
    return f"{family}/{lang_code}/{name}/{quality}/{voice}.onnx"


class PiperTTS:
    def __init__(self, voice: str, models_dir: Path, speed: float = 1.0, hf_token: str | None = None):
        from huggingface_hub import hf_hub_download

        try:
            from piper_tts import PiperVoice
            from piper_tts.config import SynthesisConfig
        except ImportError:  # piper-tts < 1.9
            from piper import PiperVoice  # type: ignore[no-redef]
            from piper.config import SynthesisConfig  # type: ignore[no-redef]

        self.name = f"piper:{voice}"
        local = models_dir / "piper"
        rel = piper_voice_file(voice)
        model = hf_hub_download("rhasspy/piper-voices", rel, local_dir=local, token=hf_token)
        hf_hub_download("rhasspy/piper-voices", rel + ".json", local_dir=local, token=hf_token)
        self.voice = PiperVoice.load(model)
        self.config = SynthesisConfig(length_scale=1.0 / speed)
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> tuple[bytes, int]:
        chunks: list[bytes] = []
        rate = self.voice.config.sample_rate
        with self._lock:
            for chunk in self.voice.synthesize(text, self.config):
                chunks.append(chunk.audio_int16_bytes)
                rate = chunk.sample_rate
        return b"".join(chunks), rate


class KokoroTTS:
    """Kokoro-82M via kokoro-onnx: more natural, needs a newer machine (onnxruntime 1.20+, macOS 13+)."""

    def __init__(self, voice: str, models_dir: Path, speed: float = 1.0, hf_token: str | None = None):
        from huggingface_hub import hf_hub_download
        from kokoro_onnx import Kokoro

        self.name = f"kokoro:{voice}"
        local = models_dir / "kokoro"
        model = hf_hub_download("fastrtc/kokoro-onnx", "kokoro-v1.0.onnx", local_dir=local, token=hf_token)
        voices = hf_hub_download("fastrtc/kokoro-onnx", "voices-v1.0.bin", local_dir=local, token=hf_token)
        self.kokoro = Kokoro(model, voices)
        if voice not in self.kokoro.get_voices():
            raise ValueError(f"Unknown Kokoro voice '{voice}'. Try af_heart, af_bella, am_michael, bf_emma.")
        self.voice = voice
        self.speed = speed
        self.lang = "en-gb" if voice.startswith("b") else "en-us"
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> tuple[bytes, int]:
        with self._lock:
            samples, rate = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        return pcm, rate


class MacSayTTS:
    """macOS built-in voices through the `say` command: nothing to download. Indian English: Veena, Rishi."""

    RATE = 22050

    def __init__(self, voice: str, speed: float = 1.0):
        listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=30).stdout
        names = {line.split("  ")[0].strip() for line in listing.splitlines() if line.strip()}
        if voice not in names:
            log.warning("macOS voice '%s' is not installed; using Samantha", voice)
            voice = "Samantha"
        self.name = f"macos:{voice}"
        self.voice = voice
        self.words_per_min = int(185 * speed)

    def synthesize(self, text: str) -> tuple[bytes, int]:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run(
                [
                    "say",
                    "-v",
                    self.voice,
                    "-r",
                    str(self.words_per_min),
                    "-o",
                    path,
                    "--file-format=WAVE",
                    f"--data-format=LEI16@{self.RATE}",
                    "--",
                    text,
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            with wave.open(path, "rb") as w:
                return w.readframes(w.getnframes()), w.getframerate()
        finally:
            os.unlink(path)
