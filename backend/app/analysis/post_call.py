"""Post-call analysis: one Claude call with structured outputs, schema built from the agent profile."""

import json
import logging
from typing import Any

from app.core.config import get_settings
from app.llm.client import get_client, resolve_model
from app.models.agent_profile import AgentProfile, OutcomeField
from app.models.call import CallRecord

log = logging.getLogger(__name__)

OUTCOMES = [
    "goal_achieved",
    "callback_scheduled",
    "details_sent",
    "not_interested",
    "wrong_person",
    "do_not_call",
    "transferred",
    "no_conversation",
    "incomplete",
]


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _field_schema(f: OutcomeField) -> dict[str, Any]:
    base: dict[str, Any]
    if f.type == "boolean":
        base = {"type": "boolean"}
    elif f.type == "number":
        base = {"type": "number"}
    elif f.type == "string_list":
        base = {"type": "array", "items": {"type": "string"}}
    elif f.type == "enum":
        base = {"type": "string", "enum": f.options}
    else:
        base = {"type": "string"}
    if f.description:
        base["description"] = f.description
    return _nullable(base)


def outcome_schema(p: AgentProfile) -> dict[str, Any]:
    fields = {f.name: _field_schema(f) for f in p.outcome_fields}
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Two or three sentences on what happened"},
            "outcome": {"type": "string", "enum": OUTCOMES},
            "goal_achieved": {"type": "boolean"},
            "caller_sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
            "next_step": _nullable({"type": "string", "description": "Agreed follow-up, if any"}),
            "objections": {"type": "array", "items": {"type": "string"}},
            "fields": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
            "agent_issues": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Agent mistakes: wrong facts, repetition, ignored preferences, rudeness",
            },
        },
        "required": [
            "summary",
            "outcome",
            "goal_achieved",
            "caller_sentiment",
            "next_step",
            "objections",
            "fields",
            "agent_issues",
        ],
        "additionalProperties": False,
    }


def transcript_text(call: CallRecord) -> str:
    lines = []
    for t in call.transcript:
        if t.speaker == "agent":
            lines.append(f"AGENT: {t.text}")
        elif t.speaker == "caller":
            lines.append(f"CALLER: {t.text}")
        elif t.speaker == "tool":
            lines.append(f"[tool {t.tool}: {json.dumps((t.data or {}).get('input'))} -> {t.text}]")
        else:
            lines.append(f"[{t.text}]")
    return "\n".join(lines)


async def analyze_call(call: CallRecord, profile: AgentProfile, client: Any = None) -> dict[str, Any]:
    settings = get_settings()
    client = client or get_client()
    prompt = (
        f"Analyse this phone call made by an AI agent for {profile.persona.company}.\n"
        f"Agent goal: {profile.goal.primary}\n"
        f"Success criteria: {profile.goal.success_criteria or 'n/a'}\n\n"
        "Fill every field from the transcript only. Use null when the call did not reveal a value.\n\n"
        f"<transcript>\n{transcript_text(call)}\n</transcript>"
    )
    response = await client.messages.create(
        model=resolve_model(settings.analysis_model),
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": outcome_schema(profile)}},
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("analysis declined by the model")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
