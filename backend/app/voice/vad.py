"""Voice activity detection and turn detection.

`SileroVAD` runs the Silero model that ships inside faster-whisper (no download). `EnergyVAD` is a
dependency-free fallback that works with a headset in a quiet room. `TurnDetector` turns per-frame
speech probabilities into "caller started speaking" and "caller finished an utterance" events.
"""

import logging
import os
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.voice.audio import SAMPLE_RATE

log = logging.getLogger(__name__)

FRAME = 512  # samples per VAD frame at 16 kHz (32 ms)
FRAME_MS = FRAME * 1000 / SAMPLE_RATE


class VAD(Protocol):
    name: str

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability (0..1) for one FRAME-sample float32 frame."""
        ...

    def reset(self) -> None: ...


class EnergyVAD:
    """Loudness against an adaptive noise floor. Good enough with a headset; Silero is better."""

    name = "energy"

    def __init__(self, ratio: float = 3.0, min_level: float = 0.006):
        self.ratio = ratio
        self.min_level = min_level
        self.reset()

    def reset(self) -> None:
        self.noise = 0.003

    def __call__(self, frame: np.ndarray) -> float:
        level = float(np.sqrt(np.mean(frame * frame)) + 1e-9)
        threshold = max(self.min_level, self.noise * self.ratio)
        prob = float(np.clip((level - threshold / 2) / threshold, 0.0, 1.0))
        if prob < 0.5:  # adapt the floor only on non-speech frames
            self.noise = 0.95 * self.noise + 0.05 * level
        return prob


class SileroVAD:
    """Streaming Silero VAD v6 (the ONNX model bundled with faster-whisper)."""

    name = "silero"
    CONTEXT = 64

    def __init__(self, model_path: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=opts)
        names = {i.name for i in self.session.get_inputs()}
        if names != {"input", "h", "c"}:
            raise RuntimeError(f"unexpected Silero VAD model inputs: {sorted(names)}")
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(self.CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame.astype(np.float32)])[None, :]
        out, self.h, self.c = self.session.run(None, {"input": x, "h": self.h, "c": self.c})
        self.context = frame[-self.CONTEXT :].astype(np.float32)
        return float(np.asarray(out).reshape(-1)[0])


def silero_model_path() -> str | None:
    try:
        import faster_whisper
    except ImportError:
        return None
    path = os.path.join(os.path.dirname(faster_whisper.__file__), "assets", "silero_vad_v6.onnx")
    return path if os.path.exists(path) else None


def create_vad() -> VAD:
    path = silero_model_path()
    if path:
        try:
            return SileroVAD(path)
        except Exception as e:  # missing onnxruntime or a changed model: fall back
            log.warning("Silero VAD unavailable (%s); using energy VAD", e)
    return EnergyVAD()


@dataclass
class TurnEvent:
    kind: str  # "speech_start" | "pause" | "speech_end"
    audio: np.ndarray | None = None  # the utterance so far (pause) or in full (speech_end)
    # speech_end only: the caller stayed silent since the last "pause", so a transcript of the
    # pause audio is also a transcript of the whole utterance (only silence was added).
    same_as_pause: bool = False


class TurnDetector:
    """Segments a stream of 16 kHz audio into caller utterances.

    speech_start fires after `start_ms` of speech; speech_end fires after `end_silence_ms` of silence
    and carries the utterance audio (with a little audio from before the start, so first syllables
    are not clipped). Utterances shorter than `min_utterance_ms` of speech are dropped as noise.

    pause fires after `pause_ms` of silence inside an utterance, with the audio so far, so speech-to-
    text can start while we wait to be sure the caller has finished (`early transcription`).
    """

    def __init__(
        self,
        vad: VAD,
        *,
        end_silence_ms: int = 700,
        start_ms: int = 96,
        min_utterance_ms: int = 200,
        threshold: float = 0.5,
        max_utterance_s: float = 30.0,
        pre_roll_ms: int = 320,
        pause_ms: int | None = 300,
    ):
        self.vad = vad
        self.threshold = threshold
        self.end_frames = max(1, round(end_silence_ms / FRAME_MS))
        self.start_frames = max(1, round(start_ms / FRAME_MS))
        self.min_speech_frames = max(1, round(min_utterance_ms / FRAME_MS))
        self.max_frames = int(max_utterance_s * 1000 / FRAME_MS)
        self.pause_frames = (
            max(1, round(pause_ms / FRAME_MS)) if pause_ms and pause_ms < end_silence_ms else None
        )
        self.pre_roll: deque[np.ndarray] = deque(maxlen=max(1, round(pre_roll_ms / FRAME_MS)))
        self._buf = np.zeros(0, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.frames: list[np.ndarray] = []
        self.speech_run = 0
        self.speech_frames = 0
        self.silence_run = 0
        self.paused = False  # a pause event fired and no speech has followed it
        self.pre_roll.clear()
        self.vad.reset()

    @property
    def speech_ms(self) -> float:
        return self.speech_frames * FRAME_MS

    def feed(self, audio: np.ndarray) -> list[TurnEvent]:
        events: list[TurnEvent] = []
        self._buf = np.concatenate([self._buf, audio])
        while len(self._buf) >= FRAME:
            frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            ev = self._frame(frame)
            if ev:
                events.append(ev)
        return events

    def _frame(self, frame: np.ndarray) -> TurnEvent | None:
        speech = self.vad(frame) >= self.threshold
        if not self.in_speech:
            self.pre_roll.append(frame)
            self.speech_run = self.speech_run + 1 if speech else 0
            if self.speech_run >= self.start_frames:
                self.in_speech = True
                self.frames = list(self.pre_roll)
                self.speech_frames = self.speech_run
                self.silence_run = 0
                self.pre_roll.clear()
                return TurnEvent("speech_start")
            return None

        self.frames.append(frame)
        if speech:
            self.speech_frames += 1
            self.silence_run = 0
            self.paused = False
        else:
            self.silence_run += 1
        enough = self.speech_frames >= self.min_speech_frames
        if self.silence_run >= self.end_frames or len(self.frames) >= self.max_frames:
            audio = np.concatenate(self.frames) if enough else None
            same = self.paused and self.silence_run >= self.end_frames
            self.in_speech = False
            self.frames = []
            self.speech_run = 0
            self.speech_frames = 0
            self.silence_run = 0
            self.paused = False
            return TurnEvent("speech_end", audio, same_as_pause=same)
        if self.pause_frames and self.silence_run == self.pause_frames and enough:
            self.paused = True
            return TurnEvent("pause", np.concatenate(self.frames))
        return None
