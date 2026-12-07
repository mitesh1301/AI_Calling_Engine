from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import simulations
from app.repositories.agents import AgentNotFound
from app.services.simulations import SimulationService
from app.simulator.simulation import CRITERIA, load_personas

router = APIRouter(prefix="/api", tags=["simulations"])


class StartSimulation(BaseModel):
    agent_id: str
    persona_id: str
    max_caller_turns: int = Field(default=14, ge=2, le=40)


@router.get("/personas")
async def personas() -> dict[str, Any]:
    return {"personas": [p.model_dump() for p in load_personas()], "criteria": CRITERIA}


@router.post("/simulations", status_code=201)
async def start(body: StartSimulation, svc: SimulationService = Depends(simulations)) -> dict[str, str]:
    try:
        run_id = await svc.start(body.agent_id, body.persona_id, body.max_caller_turns)
    except AgentNotFound:
        raise HTTPException(404, f"Agent '{body.agent_id}' not found") from None
    except KeyError:
        raise HTTPException(404, f"Persona '{body.persona_id}' not found") from None
    return {"id": run_id}


@router.get("/simulations")
async def list_runs(
    agent_id: str | None = None, svc: SimulationService = Depends(simulations)
) -> list[dict[str, Any]]:
    return await svc.list_all(agent_id)


@router.get("/simulations/{run_id}")
async def get_run(run_id: str, svc: SimulationService = Depends(simulations)) -> dict[str, Any]:
    run = await svc.get(run_id)
    if not run:
        raise HTTPException(404, "Simulation not found")
    return run
