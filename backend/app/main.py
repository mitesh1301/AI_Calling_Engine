import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import agents, calls, sessions, simulations, system
from app.core import db
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.repositories.agents import AgentRepository
from app.services.sessions import SessionManager
from app.services.simulations import SimulationService

log = logging.getLogger("app")


def create_app(*, connect_db: bool = True) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if connect_db:
            await db.connect(settings)
            log.info("Connected to MongoDB database '%s'", settings.mongodb_db)
        if settings.seed_domains_on_startup and settings.domains_dir.exists():
            imported = await AgentRepository(db.get_db()).seed_from_dir(settings.domains_dir)
            if imported:
                log.info("Imported domain agents: %s", ", ".join(imported))
        log.info("LLM provider: %s, default model: %s", settings.llm_provider, settings.default_llm_model)
        if settings.cors_origins:
            log.info("Open the app: %s  (start it with `npm run dev` in frontend/)", settings.cors_origins[0])
        yield
        if connect_db:
            await db.close()

    app = FastAPI(title="AI Calling Engine", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.sessions = SessionManager(db.get_db)
    app.state.simulations = SimulationService(db.get_db)
    for module in (system, agents, sessions, calls, simulations):
        app.include_router(module.router)
    return app


setup_logging()
app = create_app()
