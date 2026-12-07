"""Conversation engine: runs one call, turn by turn, independent of how audio/text gets in and out.

The text test console, the persona simulator and (from M2) the voice pipeline all drive this same
class: `start()` for the opening line, `handle_caller_turn()` per caller utterance.
"""

import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from app.agent.prompt_builder import build_call_context, build_state_note, build_system_prompt
from app.agent.templating import render
from app.agent.tools import execute_tool, tool_definitions
from app.llm.turn import LLMBackend, LLMRequest
from app.models.agent_profile import AgentProfile
from app.models.call import CallState, TranscriptEntry, TurnMetrics

log = logging.getLogger(__name__)

Emit = Callable[[dict[str, Any]], Awaitable[None]]
MAX_LLM_CALLS_PER_TURN = 4
REFUSAL_LINE = "Sorry, that's not something I can help with on this call."
EMPTY_REPLY_LINE = "Sorry, could you say that again?"


async def _no_emit(_: dict[str, Any]) -> None:
    return None


class AgentTurn:
    def __init__(self, text: str, ended: bool, metrics: TurnMetrics):
        self.text = text
        self.ended = ended
        self.metrics = metrics


class ConversationEngine:
    def __init__(
        self,
        profile: AgentProfile,
        llm: LLMBackend,
        *,
        model: str,
        direction: str = "outbound",
        contact: dict[str, str] | None = None,
        state_injection: str = "system",
        timezone: str = "Asia/Kolkata",
        clock: Callable[[], float] = time.monotonic,
    ):
        self.profile = profile
        self.llm = llm
        self.model = model
        self.direction = direction
        self.contact = {k: v for k, v in (contact or {}).items() if v}
        self.state_injection = state_injection
        self.timezone = timezone
        self.clock = clock

        self.system_prompt = build_system_prompt(profile)
        self.tools = tool_definitions(profile)
        self.state = CallState(stage=profile.stages[0].id)
        self.messages: list[Any] = []
        self.transcript: list[TranscriptEntry] = []
        self.started_at: float | None = None
        # Things that happened between turns (interruptions, silence prompts) for the next state note.
        self.pending_notes: list[str] = []

    # ------------------------------------------------------------------ helpers
    @property
    def ended(self) -> bool:
        return self.state.ended

    def elapsed_s(self) -> float:
        return 0.0 if self.started_at is None else self.clock() - self.started_at

    def _template_context(self) -> dict[str, Any]:
        return {"contact": self.contact, "persona": self.profile.persona.model_dump(), "agent": self.profile}

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> str:
        """Begin the call and return the agent's first line (rendered from the profile, no LLM wait)."""
        if self.started_at is not None:
            raise RuntimeError("call already started")
        self.started_at = self.clock()
        now = datetime.now(ZoneInfo(self.timezone)).strftime("%A %d %B %Y, %I:%M %p %Z")
        template = self.profile.opening
        if self.direction == "inbound" and self.profile.inbound_greeting:
            template = self.profile.inbound_greeting
        opening = render(template, self._template_context())

        self.messages.append(
            {"role": "user", "content": build_call_context(self.profile, self.direction, self.contact, now)}
        )
        self.messages.append({"role": "assistant", "content": opening})
        self.transcript.append(TranscriptEntry(speaker="event", text=f"Call started ({self.direction})"))
        self.transcript.append(TranscriptEntry(speaker="agent", text=opening))
        return opening

    def caller_hung_up(self) -> None:
        if not self.state.ended:
            self.state.ended = True
            self.state.end_reason = "caller_hung_up"
            self.transcript.append(TranscriptEntry(speaker="event", text="Caller hung up"))

    # ------------------------------------------------------------------ voice events between turns
    def note_interruption(self, heard: str) -> None:
        """The caller talked over the agent: tell the model what the caller actually heard."""
        heard = heard.strip()
        if heard:
            self.pending_notes.append(
                f'The caller interrupted you. They heard only: "{heard}" and none of the rest of your '
                "last reply. Respond to what they say now; repeat anything important they missed."
            )
        else:
            self.pending_notes.append("The caller interrupted you before hearing your last reply.")
        self.transcript.append(TranscriptEntry(speaker="event", text="Caller interrupted the agent"))

    def silence_prompt(self) -> str:
        """The caller has gone quiet: a short check-in line, recorded for the model's next turn."""
        line = "Sorry, are you still there?"
        self.pending_notes.append(f'The caller was silent for a while, so you asked: "{line}"')
        self.transcript.append(TranscriptEntry(speaker="agent", text=line, data={"kind": "silence_prompt"}))
        return line

    def end_for_silence(self) -> str:
        """End the call politely after the caller stayed silent through a check-in."""
        closing = render(self.profile.closing, self._template_context())
        line = f"I can't hear you, so I'll let you go. {closing}"
        self.state.ended = True
        self.state.end_reason = "no_response"
        self.transcript.append(TranscriptEntry(speaker="agent", text=line, data={"kind": "silence_end"}))
        self.transcript.append(TranscriptEntry(speaker="event", text="Call ended: no response from caller"))
        return line

    # ------------------------------------------------------------------ turns
    async def handle_caller_turn(self, text: str, emit: Emit = _no_emit) -> AgentTurn:
        if self.started_at is None:
            raise RuntimeError("call not started")
        if self.state.ended:
            raise RuntimeError("call has ended")

        turn_started = time.perf_counter()
        text = text.strip()
        self.state.caller_turns += 1
        self.transcript.append(TranscriptEntry(speaker="caller", text=text))

        rules = self.profile.call_rules
        if self.elapsed_s() > rules.max_duration_s * 1.25 or self.state.caller_turns > rules.max_turns:
            return await self._force_end("max_duration", emit, turn_started)

        base_len = len(self.messages)
        note = build_state_note(self.profile, self.state, self.elapsed_s())
        if self.pending_notes:
            note = "\n".join([*self.pending_notes, note])
            self.pending_notes = []
        if self.state_injection == "system":
            self.messages.append({"role": "user", "content": text})
            self.messages.append({"role": "system", "content": note})
        else:
            self.messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "text", "text": f"<call_status>{note}</call_status>"},
                    ],
                }
            )

        metrics = TurnMetrics()
        spoken: list[str] = []
        first_text_time: float | None = None
        call_has_text = False

        async def on_text(delta: str) -> None:
            nonlocal first_text_time, call_has_text
            if first_text_time is None:
                first_text_time = time.perf_counter()
            if not call_has_text:
                call_has_text = True
                if spoken:  # separate text from an earlier LLM call in this turn
                    await emit({"type": "agent_delta", "text": " "})
            await emit({"type": "agent_delta", "text": delta})

        try:
            for _ in range(MAX_LLM_CALLS_PER_TURN):
                call_has_text = False
                result = await self.llm.run(
                    LLMRequest(
                        model=self.model,
                        system=self.system_prompt,
                        messages=self.messages,
                        tools=self.tools,
                        effort=self.profile.llm.effort,
                        thinking=self.profile.llm.thinking,
                        max_tokens=self.profile.llm.max_tokens,
                    ),
                    on_text,
                )
                metrics.llm_calls += 1
                metrics.input_tokens += result.usage.get("input_tokens", 0)
                metrics.output_tokens += result.usage.get("output_tokens", 0)
                metrics.cache_read_tokens += result.usage.get("cache_read_tokens", 0)
                metrics.cache_write_tokens += result.usage.get("cache_write_tokens", 0)
                if metrics.first_text_ms is None and first_text_time is not None:
                    metrics.first_text_ms = (first_text_time - turn_started) * 1000

                self.messages.append({"role": "assistant", "content": result.content})
                if result.text.strip():
                    spoken.append(result.text.strip())

                if result.stop_reason == "refusal":
                    log.warning("Model declined a turn on agent %s", self.profile.id)
                    if not result.text.strip():
                        await emit({"type": "agent_delta", "text": REFUSAL_LINE})
                        spoken.append(REFUSAL_LINE)
                    break
                if not result.tool_uses:
                    break
                if result.stop_reason == "max_tokens":
                    log.warning("Tool input truncated at max_tokens; skipping tools this turn")
                    break

                tool_results = []
                ends_call = False
                for tu in result.tool_uses:
                    outcome = execute_tool(tu.name, tu.input, self.state, self.profile)
                    ends_call = ends_call or outcome.ends_call
                    self.transcript.append(
                        TranscriptEntry(
                            speaker="tool",
                            tool=tu.name,
                            text=outcome.result,
                            data={"input": tu.input, "is_error": outcome.is_error},
                        )
                    )
                    await emit(
                        {"type": "tool_call", "name": tu.name, "input": tu.input, "result": outcome.result}
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu.id,
                            "content": outcome.result,
                            **({"is_error": True} if outcome.is_error else {}),
                        }
                    )
                if ends_call:
                    break
                self.messages.append({"role": "user", "content": tool_results})
        except Exception:
            # Nothing from the model was kept: undo this turn so history stays valid, then report.
            if len(self.messages) > base_len and not any(
                m.get("role") == "assistant" for m in self.messages[base_len:] if isinstance(m, dict)
            ):
                del self.messages[base_len:]
                self.state.caller_turns -= 1
                self.transcript.pop()
            raise

        reply = " ".join(spoken)
        if self.state.ended and not reply:
            reply = render(self.profile.closing, self._template_context())
            await emit({"type": "agent_delta", "text": reply})
        elif not reply:
            reply = EMPTY_REPLY_LINE
            await emit({"type": "agent_delta", "text": reply})

        metrics.total_ms = (time.perf_counter() - turn_started) * 1000
        if metrics.first_text_ms is None:
            metrics.first_text_ms = metrics.total_ms
        self.transcript.append(TranscriptEntry(speaker="agent", text=reply, metrics=metrics))
        await emit({"type": "state", "state": self.state.model_dump()})
        if self.state.ended:
            self.transcript.append(
                TranscriptEntry(speaker="event", text=f"Call ended by agent: {self.state.end_reason}")
            )
        return AgentTurn(reply, self.state.ended, metrics)

    async def _force_end(self, reason: str, emit: Emit, turn_started: float) -> AgentTurn:
        closing = render(self.profile.closing, self._template_context())
        line = f"I'm sorry, we've run out of time for this call. {closing}"
        await emit({"type": "agent_delta", "text": line})
        self.state.ended = True
        self.state.end_reason = reason  # type: ignore[assignment]
        ms = (time.perf_counter() - turn_started) * 1000
        metrics = TurnMetrics(first_text_ms=ms, total_ms=ms)
        self.transcript.append(TranscriptEntry(speaker="agent", text=line, metrics=metrics))
        self.transcript.append(TranscriptEntry(speaker="event", text=f"Call ended: {reason}"))
        await emit({"type": "state", "state": self.state.model_dump()})
        return AgentTurn(line, True, metrics)
