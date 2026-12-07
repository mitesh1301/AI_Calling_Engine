"""MongoDB connection (PyMongo async API)."""

from typing import Any

from pymongo import AsyncMongoClient

from app.core.config import Settings

_client: AsyncMongoClient | None = None
_db: Any = None


async def connect(settings: Settings) -> None:
    global _client, _db
    _client = AsyncMongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000, tz_aware=True)
    _db = _client[settings.mongodb_db]
    await _client.admin.command("ping")
    await ensure_indexes(_db)


async def ensure_indexes(db: Any) -> None:
    await db.agent_versions.create_index([("agent_id", 1), ("version", -1)], unique=True)
    await db.calls.create_index([("started_at", -1)])
    await db.calls.create_index([("agent_id", 1), ("started_at", -1)])
    await db.simulation_runs.create_index([("created_at", -1)])


async def close() -> None:
    global _client, _db
    if _client is not None:
        await _client.close()
    _client = None
    _db = None


def get_db() -> Any:
    if _db is None:
        raise RuntimeError("Database is not connected")
    return _db


def set_db(db: Any) -> None:
    """Inject a database (used by tests)."""
    global _db
    _db = db
