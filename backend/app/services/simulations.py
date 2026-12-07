"""Run persona simulations in the background and store them in `simulation_runs`."""

import asyncio
import logging
import uuid
from collections.abc import Callable
from typing import Any

from app.agent.conversation import ConversationEngine
from app.core.config import get_settings
from app.llm.client import get_client, resolve_model
from app.llm.turn import ClaudeBackend, LLMBackend
from app.models.call import CallRecord, utcnow
from app.repositories.agents import AgentRepository
from app.repositories.calls import CallRepository
from app.simulator.simulation import get_persona, run_simulation

log = logging.getLogger(__name__)


def _engine_view(engine: ConversationEngine) -> dict[str, Any]:
    return {
        "transcript": [t.model_dump(mode="python") for t in engine.transcript],
        "state": engine.state.model_dump(),
    }


class SimulationService:
    def __init__(
        self,
        db_getter: Callable[[], Any],
        llm_factory: Callable[[], LLMBackend] = ClaudeBackend,
        client_getter: Callable[[], Any] = get_client,
    ):
        self._db = db_getter
        self._llm_factory = llm_factory
        self._client = client_getter
        self._tasks: set[asyncio.Task[Any]] = set()

    async def start(self, agent_id: str, persona_id: str, max_caller_turns: int = 14) -> str:
        profile, version = await AgentRepository(self._db()).get_profile(agent_id)
        persona = get_persona(persona_id)
        run_id = uuid.uuid4().hex
        await self._db().simulation_runs.insert_one(
            {
                "_id": run_id,
                "agent_id": agent_id,
                "agent_version": version,
                "agent_name": profile.name,
                "persona_id": persona.id,
                "persona_name": persona.name,
                "status": "running",
                "created_at": utcnow(),
                "transcript": [],
            }
        )
        task = asyncio.create_task(self._run(run_id, profile, version, persona, max_caller_turns))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return run_id

    async def _run(self, run_id: str, profile: Any, version: int, persona: Any, max_turns: int) -> None:
        settings = get_settings()
        runs = self._db().simulation_runs
        model = resolve_model(profile.llm.model, settings)

        async def on_turn(engine: ConversationEngine) -> None:
            await runs.update_one({"_id": run_id}, {"$set": _engine_view(engine)})

        try:
            out = await run_simulation(
                profile=profile,
                persona=persona,
                agent_llm=self._llm_factory(),
                agent_model=model,
                client=self._client(),
                caller_model=resolve_model(settings.simulator_model, settings),
                judge_model=resolve_model(settings.judge_model, settings),
                max_caller_turns=max_turns,
                state_injection=settings.state_injection,
                on_turn=on_turn,
            )
            call = CallRecord(
                id=uuid.uuid4().hex,
                agent_id=profile.id,
                agent_version=version,
                agent_name=profile.name,
                channel="simulation",
                contact=out.engine.contact,
                status="completed",
                ended_at=utcnow(),
                duration_s=round(out.duration_s, 1),
                model=model,
                transcript=out.engine.transcript,
                state=out.engine.state,
            )
            await CallRepository(self._db()).save(call)
            await runs.update_one(
                {"_id": run_id},
                {
                    "$set": {
                        **_engine_view(out.engine),
                        "status": "completed",
                        "call_id": call.id,
                        "judge": out.judge.model_dump() if out.judge else None,
                        "passed": out.passed,
                        "duration_s": round(out.duration_s, 1),
                        "finished_at": utcnow(),
                    }
                },
            )
        except Exception as e:
            log.exception("simulation %s failed", run_id)
            await runs.update_one(
                {"_id": run_id},
                {"$set": {"status": "failed", "error": f"{type(e).__name__}: {e}", "finished_at": utcnow()}},
            )

    async def list_all(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        query = {"agent_id": agent_id} if agent_id else {}
        docs = (
            await self._db()
            .simulation_runs.find(query, {"transcript": 0, "state": 0})
            .sort("created_at", -1)
            .to_list(length=200)
        )
        for d in docs:
            d["id"] = d.pop("_id")
        return docs

    async def get(self, run_id: str) -> dict[str, Any] | None:
        doc = await self._db().simulation_runs.find_one({"_id": run_id})
        if doc:
            doc["id"] = doc.pop("_id")
        return doc
