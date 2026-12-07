"""Choose, load and cache speech engines for an agent, based on SPEECH_PROFILE and the agent profile.

Engines load once per process and are shared by calls. Loading may download models (first use only)
into MODELS_DIR, so call `load_speech` through asyncio.to_thread.
"""

import importlib.util
import logging
import shutil
import sys
import threading
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, secret
from app.models.agent_profile import STTConfig, TTSConfig
from app.voice.stt import STT, FasterWhisperSTT, MoonshineSTT
from app.voice.tts import TTS, KokoroTTS, MacSayTTS, PiperTTS
from app.voice.vad import silero_model_path

log = logging.getLogger(__name__)

PROFILE_DEFAULTS: dict[str, dict[str, str]] = {
    "low": {"stt": "moonshine", "stt_model": "base", "tts": "piper"},
    "standard": {"stt": "faster_whisper", "stt_model": "small.en", "tts": "kokoro"},
    "gpu": {"stt": "faster_whisper", "stt_model": "large-v3-turbo", "tts": "kokoro"},
}
DEFAULT_VOICES = {"piper": "en_US-lessac-medium", "kokoro": "af_heart", "macos": "Samantha"}
STT_PROVIDERS = ["moonshine", "faster_whisper"]
STT_MODELS = {
    "moonshine": ["tiny", "base"],
    "faster_whisper": ["tiny.en", "base.en", "small.en", "large-v3-turbo"],
}
DEFAULT_STT_MODELS = {"moonshine": "base", "faster_whisper": "base.en"}
TTS_PROVIDERS = ["piper", "kokoro", "macos"]


class SpeechUnavailable(RuntimeError):
    pass


def installed(provider: str) -> bool:
    if provider == "faster_whisper":
        return importlib.util.find_spec("faster_whisper") is not None
    if provider == "moonshine":
        return all(
            importlib.util.find_spec(m) is not None for m in ("onnxruntime", "tokenizers", "huggingface_hub")
        )
    if provider == "piper":
        return any(importlib.util.find_spec(m) is not None for m in ("piper_tts", "piper"))
    if provider == "kokoro":
        return importlib.util.find_spec("kokoro_onnx") is not None
    if provider == "macos":
        return sys.platform == "darwin" and shutil.which("say") is not None
    return False


@dataclass(frozen=True)
class SpeechChoice:
    stt: str
    stt_model: str
    tts: str
    voice: str
    speed: float
    notes: tuple[str, ...] = ()


def choose(stt: STTConfig, tts: TTSConfig, settings: Settings) -> SpeechChoice:
    defaults = PROFILE_DEFAULTS[settings.speech_profile]
    notes: list[str] = []

    stt_provider = defaults["stt"] if stt.provider == "auto" else stt.provider
    if stt.provider == "auto" and stt.model:
        # A model name alone picks its engine: tiny.en -> faster_whisper, base -> moonshine.
        stt_provider = next(
            (p for p, models in STT_MODELS.items() if stt.model.split("/")[-1] in models), stt_provider
        )
    if stt_provider not in STT_PROVIDERS:
        raise SpeechUnavailable(f"Unknown speech-to-text provider '{stt_provider}'. Use: {STT_PROVIDERS}")
    if stt.provider == "auto" and not stt.model and not installed(stt_provider):
        other = next((p for p in STT_PROVIDERS if p != stt_provider and installed(p)), None)
        if other is not None:
            notes.append(f"{stt_provider} is not installed here, so speech-to-text uses {other}.")
            stt_provider = other
            stt = stt.model_copy(update={"model": DEFAULT_STT_MODELS[other]})
    if stt.model:
        stt_model = stt.model
    elif stt.provider == "auto":
        stt_model = defaults["stt_model"]
    else:
        stt_model = DEFAULT_STT_MODELS[stt_provider]
    if stt_provider == "moonshine" and stt_model.split("/")[-1] not in STT_MODELS["moonshine"]:
        raise SpeechUnavailable(f"Moonshine models are tiny and base, got '{stt_model}' (stt.model)")

    wanted = defaults["tts"] if tts.provider == "auto" else tts.provider
    if wanted not in TTS_PROVIDERS:
        raise SpeechUnavailable(f"Unknown text-to-speech provider '{wanted}'. Use: {TTS_PROVIDERS}")
    candidates = [wanted] + [p for p in ("piper", "macos") if p != wanted]
    tts_provider = next((p for p in candidates if installed(p)), None)
    if tts_provider is None:
        raise SpeechUnavailable(
            "No text-to-speech engine is installed. Run: pip install -r requirements-voice.txt (in backend/)"
        )
    if tts_provider != wanted:
        notes.append(f"{wanted} is not installed here, so the agent speaks with {tts_provider}.")
    if tts.provider == tts_provider and tts.voice:
        voice = tts.voice
    else:
        voice = tts.voices.get(tts_provider) or DEFAULT_VOICES[tts_provider]
    return SpeechChoice(stt_provider, stt_model, tts_provider, voice, tts.speed, tuple(notes))


_cache: dict[tuple[Any, ...], Any] = {}
_cache_lock = threading.Lock()


def _cached(key: tuple[Any, ...], make):  # type: ignore[no-untyped-def]
    with _cache_lock:
        if key not in _cache:
            _cache[key] = make()
        return _cache[key]


def load_stt(provider: str, model: str, settings: Settings) -> STT:
    if not installed(provider):
        raise SpeechUnavailable(
            f"Speech-to-text ({provider}) is not installed. Run: pip install -r requirements-voice.txt "
            "(in backend/)"
        )
    device = "cuda" if settings.speech_profile == "gpu" else "cpu"

    def make() -> STT:
        log.info("Loading speech-to-text %s/%s (first use downloads the model)", provider, model)
        token = secret(settings.hf_token)
        engine: FasterWhisperSTT | MoonshineSTT
        if provider == "moonshine":
            engine = MoonshineSTT(model, settings.models_dir, threads=settings.stt_threads, hf_token=token)
        else:
            engine = FasterWhisperSTT(
                model, settings.models_dir, device=device, threads=settings.stt_threads, hf_token=token
            )
        engine.warm_up()
        return engine

    return _cached(("stt", provider, model, device), make)


def load_tts(provider: str, voice: str, speed: float, settings: Settings) -> TTS:
    def make() -> TTS:
        log.info("Loading text-to-speech %s/%s (first use downloads the voice)", provider, voice)
        token = secret(settings.hf_token)
        if provider == "piper":
            return PiperTTS(voice, settings.models_dir, speed, hf_token=token)
        if provider == "kokoro":
            return KokoroTTS(voice, settings.models_dir, speed, hf_token=token)
        if provider == "macos":
            return MacSayTTS(voice, speed)
        raise SpeechUnavailable(f"Unknown text-to-speech provider '{provider}'")

    return _cached(("tts", provider, voice, speed), make)


def status(settings: Settings) -> dict[str, Any]:
    """What is installed and what the current profile would use; for the UI and health checks."""
    defaults = PROFILE_DEFAULTS[settings.speech_profile]
    return {
        "profile": settings.speech_profile,
        "defaults": defaults,
        "installed": {p: installed(p) for p in [*STT_PROVIDERS, *TTS_PROVIDERS]},
        "vad": "silero" if silero_model_path() else "energy",
        "ready": installed(defaults["stt"]) and any(installed(p) for p in TTS_PROVIDERS),
        "models_dir": str(settings.models_dir),
    }


@dataclass
class SpeechKit:
    vad: Any
    stt: STT
    tts: TTS
    notes: tuple[str, ...] = ()


async def load_speech_kit(stt: STTConfig, tts: TTSConfig) -> SpeechKit:
    import asyncio

    from app.core.config import get_settings
    from app.voice.vad import create_vad

    settings = get_settings()
    choice = choose(stt, tts, settings)
    stt_engine = await asyncio.to_thread(load_stt, choice.stt, choice.stt_model, settings)
    tts_engine = await asyncio.to_thread(load_tts, choice.tts, choice.voice, choice.speed, settings)
    return SpeechKit(create_vad(), stt_engine, tts_engine, choice.notes)
