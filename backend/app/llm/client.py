"""Claude client factory: Anthropic API (default) or Amazon Bedrock, chosen by LLM_PROVIDER."""

from functools import lru_cache
from typing import Any

import anthropic

from app.core.config import Settings, get_settings, secret

# Models that accept the server-side refusal fallback (`fallbacks: "default"`) on the Anthropic API.
FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def bedrock_kwargs(settings: Settings) -> dict[str, Any]:
    """Credentials for Bedrock: a Bedrock API key, an access key pair, or a profile, in that order.

    With none of them set, the SDK uses the standard AWS chain (environment, ~/.aws, SSO).
    """
    kwargs: dict[str, Any] = {"aws_region": settings.aws_region}
    api_key = secret(settings.aws_bearer_token_bedrock)
    access_key = secret(settings.aws_access_key_id)
    secret_key = secret(settings.aws_secret_access_key)
    if api_key:
        kwargs["api_key"] = api_key
    elif access_key or secret_key:
        if not (access_key and secret_key):
            raise ValueError("Set both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env, or neither.")
        kwargs.update(aws_access_key=access_key, aws_secret_key=secret_key)
        if token := secret(settings.aws_session_token):
            kwargs["aws_session_token"] = token
    elif settings.aws_profile:
        kwargs["aws_profile"] = settings.aws_profile
    return kwargs


def build_client(settings: Settings) -> Any:
    if settings.llm_provider == "bedrock":
        return anthropic.AsyncAnthropicBedrockMantle(**bedrock_kwargs(settings))
    api_key = secret(settings.anthropic_api_key)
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
