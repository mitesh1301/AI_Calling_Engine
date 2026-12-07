from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.deps import agents_repo, calls_repo
from app.models.agent_profile import AgentProfile
from app.models.call import CallRecord
from app.repositories.agents import AgentRepository
from app.repositories.calls import CallNotFound, CallRepository

router = APIRouter(prefix="/api/calls", tags=["calls"])


@router.get("")
async def list_calls(
    agent_id: str | None = None, limit: int = 100, repo: CallRepository = Depends(calls_repo)
) -> list[dict[str, Any]]:
    return await repo.list_all(agent_id=agent_id, limit=min(limit, 500))


@router.get("/{call_id}")
async def get_call(call_id: str, repo: CallRepository = Depends(calls_repo)) -> CallRecord:
    try:
        return await repo.get(call_id)
    except CallNotFound:
        raise HTTPException(404, "Call not found") from None


@router.post("/{call_id}/analyze")
async def analyze(
    call_id: str,
    request: Request,
    repo: CallRepository = Depends(calls_repo),
    agents: AgentRepository = Depends(agents_repo),
) -> CallRecord:
    """Re-run post-call analysis (uses the agent version the call ran with)."""
    try:
        rec = await repo.get(call_id)
    except CallNotFound:
        raise HTTPException(404, "Call not found") from None
    version = await agents.db.agent_versions.find_one(
        {"agent_id": rec.agent_id, "version": rec.agent_version}
    )
    if not version:
        raise HTTPException(404, "Agent version for this call no longer exists")
    await request.app.state.sessions.run_analysis(rec, AgentProfile.model_validate(version["profile"]))
    return await repo.get(call_id)
