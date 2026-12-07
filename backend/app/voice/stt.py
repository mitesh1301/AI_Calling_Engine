"""Speech-to-text engines. Each transcribes one complete caller utterance (16 kHz float32)."""

import logging
import threading
from pathlib import Path
from typing import Protocol

import numpy as np

from app.voice.audio import SAMPLE_RATE

log = logging.getLogger(__name__)


class STT(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, vocabulary: list[str] | None = None) -> str:
        """Blocking; call through asyncio.to_thread."""
        ...


class FasterWhisperSTT:
    """faster-whisper (CTranslate2). English `.en` models are smaller and more accurate for English."""

    def __init__(
        self,
        model: str,
        models_dir: Path,
        *,
        device: str = "cpu",
        threads: int = 0,
        hf_token: str | None = None,
    ):
        from faster_whisper import WhisperModel

        self.name = f"faster_whisper:{model}"
        compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(
            model,
            device=device,
            compute_type=compute_type,
            cpu_threads=threads,
            download_root=str(models_dir / "whisper"),
            use_auth_token=hf_token,
        )
        self.multilingual = not model.endswith(".en")
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, audio: np.ndarray, vocabulary: list[str] | None = None) -> str:
        prompt = ", ".join(vocabulary) + "." if vocabulary else None
        with self._lock:
            segments, _info = self.model.transcribe(
                audio.astype(np.float32),
                language="en" if self.multilingual else None,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
                initial_prompt=prompt,
            )
            parts = []
            for seg in segments:
                # Whisper invents text for noise ("Thank you."): drop segments it thinks are not speech.
                if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
                    continue
                parts.append(seg.text.strip())
        return " ".join(p for p in parts if p).strip()
