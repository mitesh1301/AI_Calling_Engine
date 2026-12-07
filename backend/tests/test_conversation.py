from pathlib import Path
from typing import Any

import pytest

from app.agent.conversation import EMPTY_REPLY_LINE, REFUSAL_LINE, ConversationEngine
from app.agent.tools import execute_tool
from app.models.call import CallState
from app.repositories.agents import profile_from_yaml

from .fakes import FakeLLM, Reply

DOMAINS = Path(__file__).resolve().parents[2] / "domains"
PROFILE = profile_from_yaml((DOMAINS / "fintech-partnerships.yaml").read_text())


def engine(replies: list[Reply], **kw: Any) -> tuple[ConversationEngine, FakeLLM]:
    llm = FakeLLM(replies)
    e = ConversationEngine(PROFILE, llm, model="claude-opus-5-5", contact={"first_name": "Rahul"}, **kw)
    return e, llm


def assert_valid_history(messages: list[dict[str, Any]]) -> None:
    """Rules the Messages API enforces on our history."""
    assert messages[0]["role"] == "user"
    for i, m in enumerate(messages):
        if m["role"] == "system":
            assert i > 0 and messages[i - 1]["role"] == "user"
            assert i == len(messages) - 1 or messages[i + 1]["role"] == "assistant"


async def test_opening_is_rendered_without_llm() -> None:
    e, llm = engine([])
    opening = e.start()
    assert opening.startswith("Hi Rahul, this is Priya, an AI assistant")
    assert llm.requests == []
    assert [m["role"] for m in e.messages] == ["user", "assistant"]


async def test_turn_streams_text_runs_tools_and_continues() -> None:
    e, llm = engine(
        [
            Reply(
                "Great! What does TableTap sell?", tools=[("update_call_state", {"stage": "confirm_context"})]
            ),
            Reply(""),  # continuation after the bookkeeping tool: nothing more to say
        ]
    )
    e.start()
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    turn = await e.handle_caller_turn("Yes, I have two minutes.", emit)
    assert turn.text == "Great! What does TableTap sell?"
    assert not turn.ended
    assert e.state.stage == "confirm_context"
    assert turn.metrics.llm_calls == 2 and turn.metrics.first_text_ms is not None
    streamed = "".join(ev["text"] for ev in events if ev["type"] == "agent_delta")
    assert streamed.strip() == "Great! What does TableTap sell?"
    assert any(ev["type"] == "tool_call" and ev["name"] == "update_call_state" for ev in events)
    assert events[-1]["type"] == "state"

    # The second request carries the tool result; the system note follows the caller's message.
    second = llm.requests[1].messages
    assert second[-1]["role"] == "user" and second[-1]["content"][0]["type"] == "tool_result"
    assert second[-3]["role"] == "system" and "Current stage: permission" in second[-3]["content"]
    assert_valid_history(e.messages)


async def test_end_call_ends_and_records_reason() -> None:
    e, _ = engine(
        [
            Reply(
                "Thanks Rahul, a specialist will call you tomorrow at 3. Bye!",
                tools=[
                    ("schedule_callback", {"time_window": "Tomorrow 3pm"}),
                    ("end_call", {"reason": "callback_scheduled", "summary": "Booked"}),
                ],
            )
        ]
    )
    e.start()
    turn = await e.handle_caller_turn("Tomorrow at 3 works.")
    assert turn.ended and e.state.end_reason == "callback_scheduled"
    assert e.state.callback and e.state.callback["time_window"] == "Tomorrow 3pm"
    with pytest.raises(RuntimeError):
        await e.handle_caller_turn("hello?")


async def test_end_call_without_goodbye_uses_closing_line() -> None:
    e, _ = engine([Reply("", tools=[("end_call", {"reason": "not_interested"})])])
    e.start()
    turn = await e.handle_caller_turn("Not interested.")
    assert turn.text == PROFILE.closing


async def test_refusal_and_empty_reply_fallbacks() -> None:
    e, _ = engine([Reply("", stop_reason="refusal"), Reply("")])
    e.start()
    assert (await e.handle_caller_turn("something")).text == REFUSAL_LINE
    assert (await e.handle_caller_turn("hmm")).text == EMPTY_REPLY_LINE
    assert_valid_history(e.messages)


async def test_failed_turn_is_rolled_back_so_history_stays_valid() -> None:
    class Boom(FakeLLM):
        async def run(self, req, on_text):
            raise ConnectionError("network down")

    e = ConversationEngine(PROFILE, Boom([]), model="m")
    e.start()
    before = list(e.messages)
    with pytest.raises(ConnectionError):
        await e.handle_caller_turn("hello")
    assert e.messages == before and e.state.caller_turns == 0
    # A later successful turn still produces a valid history.
    e.llm = FakeLLM([Reply("Hi again!")])
    await e.handle_caller_turn("hello")
    assert_valid_history(e.messages)


async def test_user_state_injection_mode_has_no_system_messages() -> None:
    e, llm = engine([Reply("Sure.")], state_injection="user")
    e.start()
    await e.handle_caller_turn("ok")
    msgs = llm.requests[0].messages
    assert all(m["role"] != "system" for m in msgs)
    assert "<call_status>" in msgs[-1]["content"][1]["text"]


async def test_turn_limit_forces_graceful_end() -> None:
    e, _ = engine([Reply("ok")] * 50)
    e.start()
    for _ in range(PROFILE.call_rules.max_turns):
        await e.handle_caller_turn("blah")
    turn = await e.handle_caller_turn("still here")
    assert turn.ended and e.state.end_reason == "max_duration"


async def test_caller_hangup() -> None:
    e, _ = engine([])
    e.start()
    e.caller_hung_up()
    assert e.ended and e.state.end_reason == "caller_hung_up"


def test_tool_validation_and_state_updates() -> None:
    s = CallState(stage="permission")
    out = execute_tool(
        "update_call_state",
        {
            "fields": [{"name": "approx_clients", "value": "200"}],
            "caller_preference": "no human",
            "off_topic_deflection": True,
        },
        s,
        PROFILE,
    )
    assert not out.is_error
    assert (
        s.fields == {"approx_clients": "200"} and s.caller_preferences == ["no human"] and s.deflections == 1
    )
    assert execute_tool("update_call_state", {"stage": "nope"}, s, PROFILE).is_error
    assert execute_tool("end_call", {"reason": "bogus"}, s, PROFILE).is_error
    assert execute_tool("not_a_tool", {}, s, PROFILE).is_error
    out = execute_tool("transfer_to_human", {"reason": "asked for a person"}, s, PROFILE)
    assert out.ends_call and s.end_reason == "transferred"
