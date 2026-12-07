from typing import Any

from fastapi import Request

from app.core.db import get_db
from app.repositories.agents import AgentRepository
from app.repositories.calls import CallRepository
from app.services.sessions import SessionManager
from app.services.simulations import SimulationService


def db() -> Any:
    return get_db()


def agents_repo() -> AgentRepository:
    return AgentRepository(get_db())


def calls_repo() -> CallRepository:
    return CallRepository(get_db())


def sessions(request: Request) -> SessionManager:
    return request.app.state.sessions


def simulations(request: Request) -> SimulationService:
    return request.app.state.simulations
