"""Audio formats shared by the browser, the speech engines and the call loop.

Caller audio arrives as 16 kHz mono signed 16-bit little-endian PCM. Agent audio goes out as binary
WebSocket messages: an 8-byte header (uint32 LE playback sequence number, uint32 LE sample rate)
followed by 16-bit mono PCM at that sample rate. The browser resamples on playback.
"""

import struct

import numpy as np

SAMPLE_RATE = 16_000
HEADER = struct.Struct("<II")


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def pack_audio(seq: int, sample_rate: int, pcm16: bytes) -> bytes:
    return HEADER.pack(seq, sample_rate) + pcm16


def unpack_audio(message: bytes) -> tuple[int, int, bytes]:
    seq, rate = HEADER.unpack_from(message)
    return seq, rate, message[HEADER.size :]


def duration_s(pcm16: bytes, sample_rate: int) -> float:
    return len(pcm16) / 2 / sample_rate
