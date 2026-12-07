"""One streamed Claude request ("LLM call") with tools.

The conversation engine depends only on the `LLMBackend` protocol, so tests and the offline demo
can swap in a scripted backend.
"""

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.config import Settings, get_settings
from app.llm.client import FALLBACK_BETA, get_client, thinking_param, use_refusal_fallback

OnText = Callable[[str], Awaitable[None]]


@dataclass
class ToolUse:
    id: str
    name: str
    input: Any


@dataclass
class LLMRequest:
    model: str
    system: str
    messages: list[Any]
    tools: list[dict[str, Any]] = field(default_factory=list)
    effort: str = "low"
    thinking: str = "adaptive"
    max_tokens: int = 2048


@dataclass
class LLMResult:
    # Assistant content exactly as returned (SDK block objects). Append it to history unchanged:
    # thinking blocks must be passed back as they came.
    content: list[Any]
    text: str
    tool_uses: list[ToolUse]
    stop_reason: str | None
    first_text_ms: float | None
    total_ms: float
    usage: dict[str, int]


class LLMBackend(Protocol):
    async def run(self, req: LLMRequest, on_text: OnText) -> LLMResult: ...


class ClaudeBackend:
    def __init__(self, client: Any = None, settings: Settings | None = None):
        self._client = client
        self._settings = settings

    @property
    def client(self) -> Any:
        return self._client or get_client()

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    async def run(self, req: LLMRequest, on_text: OnText) -> LLMResult:
        params: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            # The system prompt is stable per agent version: cache it explicitly, and let automatic
            # caching cover the growing conversation.
            "system": [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}],
            "messages": req.messages,
            "cache_control": {"type": "ephemeral"},
            "output_config": {"effort": req.effort},
        }
        if req.tools:
            params["tools"] = req.tools
        thinking = thinking_param(req.model, req.thinking)
        if thinking:
            params["thinking"] = thinking

        if use_refusal_fallback(req.model, self.settings):
            manager = self.client.beta.messages.stream(**params, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            manager = self.client.messages.stream(**params)

        started = time.perf_counter()
        first_text_ms: float | None = None
        async with manager as stream:
            async for event in stream:
                if event.type == "text" and event.text:
                    if first_text_ms is None:
                        first_text_ms = (time.perf_counter() - started) * 1000
                    await on_text(event.text)
            final = await stream.get_final_message()

        text = "".join(b.text for b in final.content if getattr(b, "type", None) == "text")
        tool_uses = [
            ToolUse(id=b.id, name=b.name, input=b.input)
            for b in final.content
            if getattr(b, "type", None) == "tool_use"
        ]
        u = final.usage
        usage = {
            "input_tokens": u.input_tokens or 0,
            "output_tokens": u.output_tokens or 0,
            "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        }
        return LLMResult(
            content=list(final.content),
            text=text,
            tool_uses=tool_uses,
            stop_reason=final.stop_reason,
            first_text_ms=first_text_ms,
            total_ms=(time.perf_counter() - started) * 1000,
            usage=usage,
        )
