"""Settings and credentials: .env.example matches the app, and Bedrock credentials are passed through."""

import re

import pytest

from app.core.config import REPO_ROOT, Settings, secret
from app.llm.client import bedrock_kwargs


def test_env_example_only_lists_real_settings() -> None:
    text = (REPO_ROOT / ".env.example").read_text()
    names = re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.M)
    assert "ANTHROPIC_API_KEY" in names and "HF_TOKEN" in names
    unknown = [n for n in names if n.lower() not in Settings.model_fields]
    assert unknown == [], f".env.example has variables the app never reads: {unknown}"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore AWS / Hugging Face variables from the shell running the tests."""
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_PROFILE",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


def _settings(**kw: str) -> Settings:
    base = dict(_env_file=None, llm_provider="bedrock", aws_region="ap-south-1")
    return Settings(**{**base, **kw})  # type: ignore[arg-type]


def test_bedrock_credentials_by_priority() -> None:
    assert bedrock_kwargs(_settings()) == {"aws_region": "ap-south-1"}
    assert bedrock_kwargs(_settings(aws_profile="work"))["aws_profile"] == "work"
    keys = bedrock_kwargs(
        _settings(
            aws_access_key_id="AKIA1",
            aws_secret_access_key="s3cret",
            aws_session_token="tok",
            aws_profile="x",
        )
    )
    assert keys == {
        "aws_region": "ap-south-1",
        "aws_access_key": "AKIA1",
        "aws_secret_key": "s3cret",
        "aws_session_token": "tok",
    }
    api = bedrock_kwargs(_settings(aws_bearer_token_bedrock="bedrock-key", aws_access_key_id="AKIA1"))
    assert api == {"aws_region": "ap-south-1", "api_key": "bedrock-key"}
    with pytest.raises(ValueError, match="both"):
        bedrock_kwargs(_settings(aws_access_key_id="AKIA1"))


def test_blank_secrets_count_as_unset() -> None:
    s = _settings(aws_access_key_id="  ", aws_secret_access_key="", hf_token="")
    assert secret(s.aws_access_key_id) is None and secret(s.hf_token) is None
    assert bedrock_kwargs(s) == {"aws_region": "ap-south-1"}
