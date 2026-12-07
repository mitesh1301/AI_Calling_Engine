"""Call tools: JSON schemas sent to Claude, input validation, and handlers that update CallState.

In Phase 1 the "external" actions (callback booking, sending details, transfer) are recorded on
the call, not executed; Phase 2 connects them to real systems.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from app.models.agent_profile import AgentProfile
from app.models.call import CallState

END_REASONS = [
    "goal_achieved",
    "callback_scheduled",
    "details_sent",
    "not_interested",
    "wrong_person",
    "do_not_call",
    "voicemail",
    "other",
]


class _In(BaseModel):
    model_config = ConfigDict(extra="ignore")


class FieldValue(_In):
    name: str
    value: str


class UpdateCallStateIn(_In):
    stage: str | None = None
    fields: list[FieldValue] = []
    caller_preference: str | None = None
    off_topic_deflection: bool = False


class ScheduleCallbackIn(_In):
    time_window: str
    notes: str = ""


class TransferIn(_In):
    reason: str


class SendDetailsIn(_In):
    channel: Literal["sms", "whatsapp", "email"]
    destination: str = ""
    content_summary: str = ""


class DoNotCallIn(_In):
    reason: str = ""


class EndCallIn(_In):
    reason: Literal[
        "goal_achieved",
        "callback_scheduled",
        "details_sent",
        "not_interested",
        "wrong_person",
        "do_not_call",
        "voicemail",
        "other",
    ]
    summary: str = ""


def tool_definitions(p: AgentProfile) -> list[dict[str, Any]]:
    stage_ids = [s.id for s in p.stages]
    defs: dict[str, dict[str, Any]] = {
        "update_call_state": {
            "name": "update_call_state",
            "description": (
                "Silent bookkeeping. Record a stage change, details the caller gave, a preference they "
                "stated, or that you deflected an off-topic question. Include only what changed."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "stage": {"type": "string", "enum": stage_ids, "description": "New current stage"},
                    "fields": {
                        "type": "array",
                        "description": "Details learned, e.g. {name: 'callback_time', value: 'Tue 3pm'}",
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}, "value": {"type": "string"}},
                            "required": ["name", "value"],
                        },
                    },
                    "caller_preference": {
                        "type": "string",
                        "description": "A preference in a few words, e.g. 'does not want a human callback'",
                    },
                    "off_topic_deflection": {
                        "type": "boolean",
                        "description": "True if you just deflected an off-topic question",
                    },
                },
            },
        },
        "schedule_callback": {
            "name": "schedule_callback",
            "description": "Book a callback the caller agreed to.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "time_window": {"type": "string", "description": "e.g. 'Tomorrow 3-4pm'"},
                    "notes": {"type": "string"},
                },
                "required": ["time_window"],
            },
        },
        "transfer_to_human": {
            "name": "transfer_to_human",
            "description": "Transfer the call to a human colleague. Ends your part of the call.",
            "input_schema": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
        "send_details": {
            "name": "send_details",
            "description": "Send written information to the caller.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["sms", "whatsapp", "email"]},
                    "destination": {"type": "string", "description": "Number or address if given"},
                    "content_summary": {"type": "string"},
                },
                "required": ["channel"],
            },
        },
        "add_to_do_not_call": {
            "name": "add_to_do_not_call",
            "description": "Record that the caller asked not to be called again.",
            "input_schema": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
            },
        },
        "end_call": {
            "name": "end_call",
            "description": "Hang up. Say goodbye in the same reply before calling this.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "enum": END_REASONS},
                    "summary": {"type": "string", "description": "One sentence on how the call went"},
                },
                "required": ["reason"],
            },
        },
    }
    return [defs[name] for name in p.tools]


@dataclass
class ToolOutcome:
    result: str
    is_error: bool = False
    ends_call: bool = False


def execute_tool(name: str, raw: Any, state: CallState, p: AgentProfile) -> ToolOutcome:
    if name not in p.tools:
        return ToolOutcome(f"Unknown tool {name}", is_error=True)
    try:
        if name == "update_call_state":
            a = UpdateCallStateIn.model_validate(raw)
            changes = []
            if a.stage:
                if not p.stage(a.stage):
                    return ToolOutcome(f"Unknown stage {a.stage}", is_error=True)
                state.stage = a.stage
                changes.append(f"stage={a.stage}")
            for f in a.fields:
                state.fields[f.name] = f.value
                changes.append(f"{f.name} saved")
            if a.caller_preference and a.caller_preference not in state.caller_preferences:
                state.caller_preferences.append(a.caller_preference)
                changes.append("preference noted")
            if a.off_topic_deflection:
                state.deflections += 1
                changes.append(f"deflections={state.deflections}/{p.guardrails.max_deflections}")
            return ToolOutcome("ok: " + (", ".join(changes) or "no change"))

        if name == "schedule_callback":
            a = ScheduleCallbackIn.model_validate(raw)
            state.callback = {**a.model_dump(), "booked_at": datetime.now(UTC).isoformat()}
            return ToolOutcome(f"Callback booked for {a.time_window}.")

        if name == "send_details":
            a = SendDetailsIn.model_validate(raw)
            state.details_sent.append(a.model_dump())
            return ToolOutcome(f"Details queued via {a.channel}.")

        if name == "add_to_do_not_call":
            DoNotCallIn.model_validate(raw or {})
            state.do_not_call = True
            return ToolOutcome("Number added to the do-not-call list.")

        if name == "transfer_to_human":
            a = TransferIn.model_validate(raw)
            state.transfer = a.model_dump()
            state.ended = True
            state.end_reason = "transferred"
            state.end_summary = a.reason
            return ToolOutcome("Transfer started.", ends_call=True)

        if name == "end_call":
            a = EndCallIn.model_validate(raw)
            state.ended = True
            state.end_reason = a.reason
            state.end_summary = a.summary
            return ToolOutcome("Call ended.", ends_call=True)
    except ValidationError as e:
        return ToolOutcome(f"Invalid input: {e.errors(include_url=False)}", is_error=True)
    return ToolOutcome(f"Unhandled tool {name}", is_error=True)
