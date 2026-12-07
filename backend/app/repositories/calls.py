from typing import Any

from app.models.call import CallRecord

SUMMARY_FIELDS = {
    "_id": 1,
    "agent_id": 1,
    "agent_name": 1,
    "agent_version": 1,
    "channel": 1,
    "direction": 1,
    "contact": 1,
    "status": 1,
    "started_at": 1,
    "duration_s": 1,
    "state.end_reason": 1,
    "analysis.summary": 1,
    "analysis.goal_achieved": 1,
}


class CallNotFound(Exception):
    pass


class CallRepository:
    def __init__(self, db: Any):
        self.db = db

    async def save(self, call: CallRecord) -> None:
        doc = call.model_dump(mode="python")
        doc["_id"] = doc.pop("id")
        await self.db.calls.replace_one({"_id": doc["_id"]}, doc, upsert=True)

    async def get(self, call_id: str) -> CallRecord:
        doc = await self.db.calls.find_one({"_id": call_id})
        if not doc:
            raise CallNotFound(call_id)
        doc["id"] = doc.pop("_id")
        return CallRecord.model_validate(doc)

    async def list_all(self, agent_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = {"agent_id": agent_id} if agent_id else {}
        docs = await self.db.calls.find(query, SUMMARY_FIELDS).sort("started_at", -1).to_list(length=limit)
        out = []
        for d in docs:
            d["id"] = d.pop("_id")
            out.append(d)
        return out
