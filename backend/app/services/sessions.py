"""Live call sessions: one ConversationEngine per active call, persisted as a CallRecord."""

import asyncio
import logging
import uuid
from collections.abc import Callable
from typing import Any

from app.agent.conversation import ConversationEngine, Emit
from app.analysis.post_call import analyze_call
from app.core.config import get_settings
from app.llm.client import resolve_model
from app.llm.turn import ClaudeBackend, LLMBackend
from app.models.agent_profile import AgentProfile
from app.models.call import CallRecord, utcnow
from app.repositories.agents import AgentRepository
from app.repositories.calls import CallRepository

log = logging.getLogger(__name__)


class SessionNotFound(Exception):
    pass


class LiveSession:
    def __init__(self, record: CallRecord, engine: ConversationEngine, profile: AgentProfile):
        self.record = record
        self.engine = engine
        self.profile = profile
        self.lock = asyncio.Lock()

    @property
    def id(self) -> str:
        return self.record.id


class SessionManager:
    def __init__(
        self,
        db_getter: Callable[[], Any],
        llm_factory: Callable[[], LLMBackend] = ClaudeBackend,
        analyzer: Callable[..., Any] | None = analyze_call,
    ):
        self._db = db_getter
        self._llm_factory = llm_factory
        self._analyzer = analyzer
        self.sessions: dict[str, LiveSession] = {}
        self._tasks: set[asyncio.Task[Any]] = set()

    def get(self, call_id: str) -> LiveSession:
        try:
            return self.sessions[call_id]
        except KeyError:
            raise SessionNotFound(call_id) from None

    async def create(
        self, agent_id: str, direction: str, contact: dict[str, str], channel: str = "text"
    ) -> LiveSession:
        settings = get_settings()
        profile, version = await AgentRepository(self._db()).get_profile(agent_id)
        model = resolve_model(profile.llm.model, settings)
        engine = ConversationEngine(
            profile,
            self._llm_factory(),
            model=model,
            direction=direction,
            contact=contact,
            state_injection=settings.state_injection,
        )
        record = CallRecord(
            id=uuid.uuid4().hex,
            agent_id=profile.id,
            agent_version=version,
            agent_name=profile.name,
            channel=channel,  # type: ignore[arg-type]
            direction=direction,  # type: ignore[arg-type]
            contact=engine.contact,
            model=model,
        )
        engine.start()
        session = LiveSession(record, engine, profile)
        self.sessions[record.id] = session
        await self._persist(session)
        return session

    async def caller_turn(self, call_id: str, text: str, emit: Emit) -> dict[str, Any]:
        session = self.get(call_id)
        async with session.lock:
            if session.engine.ended:
                raise RuntimeError("call has ended")
            turn = await session.engine.handle_caller_turn(text, emit)
            await self._persist(session)
            if turn.ended:
                await self._finish(session)
            return {
                "text": turn.text,
                "ended": turn.ended,
                "end_reason": session.engine.state.end_reason,
                "metrics": turn.metrics.model_dump(),
            }

    async def hangup(self, call_id: str) -> None:
        session = self.get(call_id)
        async with session.lock:
            session.engine.caller_hung_up()
            await self._finish(session)

    async def save(self, session: LiveSession) -> None:
        """Persist the latest transcript and metrics (also after the call has finished)."""
        await self._persist(session)

    async def end_if_ended(self, session: LiveSession) -> None:
        """Finish a call the engine ended outside a caller turn (e.g. caller stayed silent)."""
        async with session.lock:
            if session.engine.ended:
                await self._finish(session)

    async def _persist(self, session: LiveSession) -> None:
        session.record.transcript = list(session.engine.transcript)
        session.record.state = session.engine.state
        await CallRepository(self._db()).save(session.record)

    async def _finish(self, session: LiveSession) -> None:
        rec = session.record
        if rec.status != "in_progress":
            return
        rec.status = "completed"
        rec.ended_at = utcnow()
        rec.duration_s = round(session.engine.elapsed_s(), 1)
        await self._persist(session)
        self.sessions.pop(rec.id, None)
        if self._analyzer:
            task = asyncio.create_task(self.run_analysis(rec, session.profile))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def run_analysis(self, rec: CallRecord, profile: AgentProfile) -> None:
        if not self._analyzer:
            return
        try:
            rec.analysis = await self._analyzer(rec, profile)
            rec.analysis_error = None
        except Exception as e:  # analysis must never break the call flow
            log.exception("post-call analysis failed for %s", rec.id)
            rec.analysis_error = f"{type(e).__name__}: {e}"
        await CallRepository(self._db()).save(rec)
