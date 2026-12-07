"""Test doubles: a scripted LLM backend for the engine, and a minimal fake Anthropic client."""

import copy
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from app.llm.turn import LLMRequest, LLMResult, ToolUse


@dataclass
class Reply:
    text: str = ""
    tools: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    stop_reason: str | None = None


class FakeLLM:
    """Plays back scripted replies; records each request's messages for inspection."""

    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.requests: list[LLMRequest] = []
        self._n = 0

    async def run(self, req: LLMRequest, on_text) -> LLMResult:
        self.requests.append(LLMRequest(**{**req.__dict__, "messages": copy.deepcopy(req.messages)}))
        r = self.replies.pop(0) if self.replies else Reply(text="Okay.")
        content: list[dict[str, Any]] = []
        if r.text:
            for word in r.text.split(" "):
                await on_text(word + " ")
            content.append({"type": "text", "text": r.text})
        uses = []
        for name, args in r.tools:
            self._n += 1
            uses.append(ToolUse(id=f"toolu_{self._n}", name=name, input=args))
            content.append({"type": "tool_use", "id": f"toolu_{self._n}", "name": name, "input": args})
        stop = r.stop_reason or ("tool_use" if uses else "end_turn")
        return LLMResult(
            content=content,
            text=r.text,
            tool_uses=uses,
            stop_reason=stop,
            first_text_ms=1.0 if r.text else None,
            total_ms=2.0,
            usage={"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0, "cache_write_tokens": 0},
        )


class _Messages:
    def __init__(self, texts: list[str], parsed: list[Any]):
        self.texts = list(texts)
        self.parsed = list(parsed)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self.texts.pop(0) if self.texts else "[HANG UP]"
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn")

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(parsed_output=self.parsed.pop(0), stop_reason="end_turn")


class FakeAnthropic:
    def __init__(self, texts: list[str] | None = None, parsed: list[Any] | None = None):
        self.messages = _Messages(texts or [], parsed or [])


def analysis_json(**overrides: Any) -> str:
    data = {
        "summary": "Test call.",
        "outcome": "callback_scheduled",
        "goal_achieved": True,
        "caller_sentiment": "positive",
        "next_step": "Specialist callback",
        "objections": [],
        "fields": {},
        "agent_issues": [],
    }
    data.update(overrides)
    return json.dumps(data)
