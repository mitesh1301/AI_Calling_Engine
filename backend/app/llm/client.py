"""Claude client factory: Anthropic API (default) or Amazon Bedrock, chosen by LLM_PROVIDER."""

from functools import lru_cache
from typing import Any

import anthropic

from app.core.config import Settings, get_settings

# Models that accept the server-side refusal fallback (`fallbacks: "default"`) on the Anthropic API.
FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_client(settings: Settings) -> Any:
    if settings.llm_provider == "bedrock":
        return anthropic.AsyncAnthropicBedrockMantle(
            aws_region=settings.aws_region,
            aws_profile=settings.aws_profile or None,
        )
    api_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    # With no key here the SDK falls back to ANTHROPIC_API_KEY or an `ant auth login` profile.
    return anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()


@lru_cache
def get_client() -> Any:
    return build_client(get_settings())


def resolve_model(model: str | None, settings: Settings | None = None) -> str:
    """Return the provider-specific model ID (Bedrock IDs take an `anthropic.` prefix)."""
    settings = settings or get_settings()
    name = model or settings.default_llm_model
    if settings.llm_provider == "bedrock" and not name.startswith("anthropic."):
        return f"anthropic.{name}"
    return name


def base_model_name(model_id: str) -> str:
    return model_id.removeprefix("anthropic.")


def thinking_param(model_id: str, mode: str) -> dict[str, Any] | None:
    """Thinking config for a model. None means: omit the parameter (adaptive by default)."""
    name = base_model_name(model_id)
    if mode == "off":
        if name.startswith("claude-haiku-5"):
            return {"type": "disabled"}
        if name == "claude-sonnet-5-5":
            return {"type": "between_tools"}
        # Opus 5.5 and Fable models cannot turn thinking off; low effort keeps it short.
        return None
    return {"type": "adaptive"}


def use_refusal_fallback(model_id: str, settings: Settings) -> bool:
    return (
        settings.llm_refusal_fallback
        and settings.llm_provider == "anthropic"
        and base_model_name(model_id) in FALLBACK_MODELS
    )
