from typing import Any

import yaml
from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import ValidationError

from app.agent.prompt_builder import build_system_prompt
from app.agent.tools import tool_definitions
from app.api.deps import agents_repo
from app.models.agent_profile import AgentProfile
from app.repositories.agents import AgentNotFound, AgentRepository, profile_from_yaml

router = APIRouter(prefix="/api/agents", tags=["agents"])

YamlBody = Body(..., media_type="text/plain")


def _parse(text: str) -> AgentProfile:
    try:
        return profile_from_yaml(text)
    except ValidationError as e:
        raise HTTPException(
            422,
            detail=[
                {"loc": ".".join(str(x) for x in err["loc"]), "msg": err["msg"]}
                for err in e.errors(include_url=False)
            ],
        ) from e
    except (ValueError, yaml.YAMLError) as e:
        raise HTTPException(422, detail=[{"loc": "yaml", "msg": str(e)}]) from e


async def _get(repo: AgentRepository, agent_id: str) -> dict[str, Any]:
    try:
        return await repo.get(agent_id)
    except AgentNotFound:
        raise HTTPException(404, f"Agent '{agent_id}' not found") from None


@router.get("")
async def list_agents(repo: AgentRepository = Depends(agents_repo)) -> list[dict[str, Any]]:
    return await repo.list_all()


@router.post("/validate")
async def validate_yaml(text: str = YamlBody) -> dict[str, Any]:
    profile = _parse(text)
    return {"ok": True, "id": profile.id, "name": profile.name}


@router.post("", status_code=201)
async def create_agent(text: str = YamlBody, repo: AgentRepository = Depends(agents_repo)) -> dict[str, Any]:
    profile = _parse(text)
    try:
        await repo.get(profile.id)
        raise HTTPException(409, f"Agent '{profile.id}' already exists")
    except AgentNotFound:
        pass
    return await repo.save(profile, note="created", yaml_text=text)


@router.get("/{agent_id}")
async def get_agent(agent_id: str, repo: AgentRepository = Depends(agents_repo)) -> dict[str, Any]:
    return await _get(repo, agent_id)


@router.get("/{agent_id}/yaml", response_model=None)
async def get_agent_yaml(agent_id: str, repo: AgentRepository = Depends(agents_repo)) -> dict[str, str]:
    try:
        return {"yaml": await repo.get_yaml(agent_id)}
    except AgentNotFound:
        raise HTTPException(404, f"Agent '{agent_id}' not found") from None


@router.put("/{agent_id}")
async def update_agent(
    agent_id: str, text: str = YamlBody, note: str = "", repo: AgentRepository = Depends(agents_repo)
) -> dict[str, Any]:
    await _get(repo, agent_id)
    profile = _parse(text)
    if profile.id != agent_id:
        raise HTTPException(
            422, detail=[{"loc": "id", "msg": "id cannot be changed; create a new agent instead"}]
        )
    return await repo.save(profile, note=note or "edited", yaml_text=text)


@router.delete("/{agent_id}", status_code=204)
async def delete_agent(agent_id: str, repo: AgentRepository = Depends(agents_repo)) -> None:
    try:
        await repo.delete(agent_id)
    except AgentNotFound:
        raise HTTPException(404, f"Agent '{agent_id}' not found") from None


@router.get("/{agent_id}/versions")
async def agent_versions(agent_id: str, repo: AgentRepository = Depends(agents_repo)) -> list[dict[str, Any]]:
    await _get(repo, agent_id)
    return await repo.versions(agent_id)


@router.get("/{agent_id}/prompt")
async def agent_prompt(agent_id: str, repo: AgentRepository = Depends(agents_repo)) -> dict[str, Any]:
    """The compiled system prompt and tools, for debugging a profile."""
    doc = await _get(repo, agent_id)
    profile = AgentProfile.model_validate(doc["profile"])
    return {"system_prompt": build_system_prompt(profile), "tools": tool_definitions(profile)}
