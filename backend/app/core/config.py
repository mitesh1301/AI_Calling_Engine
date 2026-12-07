"""Application settings, read from environment variables and the repo-root `.env` file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: Literal["anthropic", "bedrock"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    aws_region: str = "us-east-1"
    aws_profile: str | None = None
    # Bedrock credentials: either an access key pair (plus a session token for temporary
    # credentials), or a Bedrock API key. Leave empty to use AWS_PROFILE / ~/.aws / SSO.
    aws_access_key_id: SecretStr | None = None
    aws_secret_access_key: SecretStr | None = None
    aws_session_token: SecretStr | None = None
    aws_bearer_token_bedrock: SecretStr | None = None
    default_llm_model: str = "claude-opus-5-5"
    simulator_model: str = "claude-opus-5-5"
    judge_model: str = "claude-opus-5-5"
    analysis_model: str = "claude-opus-5-5"
    llm_refusal_fallback: bool = True
    # How per-turn call state reaches the model: mid-conversation system messages (current models)
    # or a text block in the user turn (any model).
    state_injection: Literal["system", "user"] = "system"

    # Speech (voice calls). The profile picks default engines and models for the hardware:
    # low = old/low-power CPUs (e.g. a 2015 Intel Mac), standard = modern laptops, gpu = NVIDIA servers.
    speech_profile: Literal["low", "standard", "gpu"] = "low"
    models_dir: Path = REPO_ROOT / "models"
    # CPU threads for speech-to-text; 0 lets the engine decide.
    stt_threads: int = 0
    # Optional Hugging Face token: faster, rate-limit-free model downloads (speech models are public).
    hf_token: SecretStr | None = None

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "calling_engine"

    # App
    domains_dir: Path = REPO_ROOT / "domains"
    seed_domains_on_startup: bool = True
    cors_origins: list[str] = ["http://localhost:5173"]


def secret(value: SecretStr | None) -> str | None:
    """The secret's text, or None when unset or blank."""
    text = value.get_secret_value().strip() if value else ""
    return text or None


@lru_cache
def get_settings() -> Settings:
    return Settings()
