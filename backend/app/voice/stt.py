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


class MoonshineSTT:
    """Moonshine (Useful Sensors, MIT): made for small CPUs; cost grows with the length of the audio.

    Whisper always processes a 30-second window, so a 2-second reply costs as much as a 30-second
    one. Moonshine only processes the audio it is given, which makes it several times faster for
    phone-call turns on older laptops. Needs only onnxruntime and tokenizers (already installed for
    faster-whisper). Models: tiny (27M parameters, fastest), base (61M, more accurate).
    """

    SHAPES = {"tiny": (6, 8, 36), "base": (8, 8, 52)}  # decoder layers, KV heads, head size
    START, END = 1, 2
    TOKENS_PER_SECOND = 6.5  # generation cap: stops runaway repetition on noise

    def __init__(self, model: str, models_dir: Path, *, threads: int = 0, hf_token: str | None = None):
        import onnxruntime as ort
        import tokenizers
        from huggingface_hub import hf_hub_download

        size = model.split("/")[-1]
        if size not in self.SHAPES:
            raise ValueError(f"Moonshine models are 'tiny' and 'base', got '{model}'")
        self.name = f"moonshine:{size}"
        self.layers, self.heads, self.head_dim = self.SHAPES[size]
        local = models_dir / "moonshine"
        files = [
            hf_hub_download(
                "UsefulSensors/moonshine",
                f"{part}.onnx",
                subfolder=f"onnx/merged/{size}/float",
                local_dir=local,
                token=hf_token,
            )
            for part in ("encoder_model", "decoder_model_merged")
        ]
        tok = hf_hub_download(
            f"UsefulSensors/moonshine-{size}", "tokenizer.json", local_dir=local / size, token=hf_token
        )
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        self.encoder = ort.InferenceSession(files[0], sess_options=opts, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(files[1], sess_options=opts, providers=["CPUExecutionProvider"])
        self.tokenizer = tokenizers.Tokenizer.from_file(tok)
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, audio: np.ndarray, vocabulary: list[str] | None = None) -> str:
        seconds = len(audio) / SAMPLE_RATE
        if seconds < 0.1:
            return ""
        audio = audio[: 64 * SAMPLE_RATE].astype(np.float32)[None, :]  # model limit: 64 s
        max_tokens = min(192, int(seconds * self.TOKENS_PER_SECOND) + 10)
        with self._lock:
            hidden = self.encoder.run(None, {"input_values": audio})[0]
            empty = np.zeros((0, self.heads, 1, self.head_dim), dtype=np.float32)
            past = {
                f"past_key_values.{i}.{a}.{b}": empty
                for i in range(self.layers)
                for a in ("decoder", "encoder")
                for b in ("key", "value")
            }
            tokens = [self.START]
            for step in range(max_tokens):
                outputs = self.decoder.run(
                    None,
                    {
                        "input_ids": np.array([[tokens[-1]]], dtype=np.int64),
                        "encoder_hidden_states": hidden,
                        "use_cache_branch": np.array([step > 0]),
                        **past,
                    },
                )
                token = int(outputs[0][0, -1].argmax())
                if token == self.END:
                    break
                tokens.append(token)
                for key, value in zip(list(past), outputs[1:], strict=True):
                    # Encoder cross-attention cache is computed once, on the first step.
                    if step == 0 or ".decoder." in key:
                        past[key] = value
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
