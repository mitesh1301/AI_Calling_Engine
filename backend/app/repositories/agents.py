"""Agents and their versions.

`agents` holds the current profile per agent (`_id` = profile slug). Every save also writes an
immutable row to `agent_versions`, so each call can point at the exact config it ran with.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.models.agent_profile import AgentProfile
from app.models.call import utcnow


class AgentNotFound(Exception):
    pass


def profile_from_yaml(text: str) -> AgentProfile:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("YAML must be a mapping")
    return AgentProfile.model_validate(data)


def profile_to_yaml(profile: AgentProfile) -> str:
    return yaml.safe_dump(
        profile.model_dump(mode="json", exclude_defaults=False),
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )


class AgentRepository:
    def __init__(self, db: Any):
        self.db = db

    @staticmethod
    def _out(doc: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": doc["_id"],
            "version": doc["version"],
            "updated_at": doc["updated_at"],
            "created_at": doc["created_at"],
            "profile": doc["profile"],
        }

    async def list_all(self) -> list[dict[str, Any]]:
        docs = await self.db.agents.find().sort("updated_at", -1).to_list(length=500)
        return [self._out(d) for d in docs]

    async def get(self, agent_id: str) -> dict[str, Any]:
        doc = await self.db.agents.find_one({"_id": agent_id})
        if not doc:
            raise AgentNotFound(agent_id)
        return self._out(doc)

    async def get_yaml(self, agent_id: str) -> str:
        doc = await self.db.agents.find_one({"_id": agent_id})
        if not doc:
            raise AgentNotFound(agent_id)
        return doc.get("yaml") or profile_to_yaml(AgentProfile.model_validate(doc["profile"]))

    async def get_profile(self, agent_id: str) -> tuple[AgentProfile, int]:
        doc = await self.get(agent_id)
        return AgentProfile.model_validate(doc["profile"]), doc["version"]

    async def save(
        self, profile: AgentProfile, note: str = "", yaml_text: str | None = None
    ) -> dict[str, Any]:
        """Create the agent or add a new version. `yaml_text` keeps the author's YAML (comments, layout)."""
        now = utcnow()
        existing = await self.db.agents.find_one({"_id": profile.id})
        version = (existing["version"] + 1) if existing else 1
        data = profile.model_dump(mode="json")
        await self.db.agent_versions.insert_one(
            {
                "agent_id": profile.id,
                "version": version,
                "profile": data,
                "yaml": yaml_text,
                "note": note,
                "created_at": now,
            }
        )
        doc = {
            "_id": profile.id,
            "version": version,
            "profile": data,
            "yaml": yaml_text,
            "updated_at": now,
            "created_at": existing["created_at"] if existing else now,
        }
        await self.db.agents.replace_one({"_id": profile.id}, doc, upsert=True)
        return self._out(doc)

    async def versions(self, agent_id: str) -> list[dict[str, Any]]:
        docs = (
            await self.db.agent_versions.find({"agent_id": agent_id}, {"profile": 0})
            .sort("version", -1)
            .to_list(length=200)
        )
        return [
            {"version": d["version"], "note": d.get("note", ""), "created_at": d["created_at"]} for d in docs
        ]

    async def delete(self, agent_id: str) -> None:
        res = await self.db.agents.delete_one({"_id": agent_id})
        if res.deleted_count == 0:
            raise AgentNotFound(agent_id)

    async def seed_from_dir(self, directory: Path) -> list[str]:
        """Import domains/*.yaml for agents that don't exist yet. Returns ids imported."""
        imported = []
        for path in sorted(directory.glob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            try:
                profile = profile_from_yaml(text)
            except (ValidationError, ValueError, yaml.YAMLError) as e:
                raise ValueError(f"{path.name}: {e}") from e
            if not await self.db.agents.find_one({"_id": profile.id}, {"_id": 1}):
                await self.save(profile, note=f"imported from {path.name}", yaml_text=text)
                imported.append(profile.id)
        return imported
