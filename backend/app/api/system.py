import inspect
import os
from typing import Any

from fastapi import APIRouter

from app.core.config import get_settings, secret
from app.core.db import get_db
from app.voice import engines

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    db_ok = True
    db_error = None
    try:
        await get_db().command("ping")
    except Exception as e:
        db_ok, db_error = False, str(e)
    key_set = bool(secret(settings.anthropic_api_key)) or bool(os.environ.get("ANTHROPIC_API_KEY"))
    if settings.llm_provider == "bedrock":
        if secret(settings.aws_bearer_token_bedrock):
            aws_source = "Bedrock API key (AWS_BEARER_TOKEN_BEDROCK)"
        elif secret(settings.aws_access_key_id):
            aws_source = "access key (AWS_ACCESS_KEY_ID)"
        elif settings.aws_profile:
            aws_source = f"AWS profile '{settings.aws_profile}'"
        else:
            aws_source = "default AWS credential chain (~/.aws, environment, SSO)"
    return {
        "status": "ok" if db_ok else "degraded",
        "db": {"ok": db_ok, "error": db_error, "name": settings.mongodb_db},
        "llm": {
            "provider": settings.llm_provider,
            "default_model": settings.default_llm_model,
            "credentials_configured": key_set if settings.llm_provider == "anthropic" else None,
            "aws_credentials": aws_source if settings.llm_provider == "bedrock" else None,
        },
    }


@router.get("/speech")
async def speech() -> dict[str, Any]:
    """Installed speech engines and the defaults for SPEECH_PROFILE."""
    return engines.status(get_settings())


@router.get("/stats")
async def stats() -> dict[str, Any]:
    db = get_db()
    calls = db.calls
    cursor = calls.aggregate(
        [{"$group": {"_id": "$state.end_reason", "n": {"$sum": 1}}}, {"$sort": {"n": -1}}]
    )
    if inspect.isawaitable(cursor):  # PyMongo async returns a coroutine; test doubles may not
        cursor = await cursor
    by_reason = await cursor.to_list(length=50)
    return {
        "agents": await db.agents.count_documents({}),
        "calls": await calls.count_documents({}),
        "calls_by_channel": {
            ch: await calls.count_documents({"channel": ch})
            for ch in ("text", "simulation", "web_voice", "phone")
        },
        "goal_achieved": await calls.count_documents({"analysis.goal_achieved": True}),
        "end_reasons": {str(r["_id"]): r["n"] for r in by_reason},
        "simulations": await db.simulation_runs.count_documents({}),
        "simulations_passed": await db.simulation_runs.count_documents({"passed": True}),
    }
