import json
from pathlib import Path

from app.analysis.post_call import analyze_call
from app.models.call import CallRecord, TranscriptEntry
from app.repositories.agents import profile_from_yaml
from app.simulator.simulation import (
    CriterionScore,
    JudgeResult,
    get_persona,
    load_personas,
    passed,
    run_simulation,
)

from .fakes import FakeAnthropic, FakeLLM, Reply, analysis_json

DOMAINS = Path(__file__).resolve().parents[2] / "domains"
PROFILE = profile_from_yaml((DOMAINS / "fintech-partnerships.yaml").read_text())


def judge(overall: int, low: int = 4) -> JudgeResult:
    return JudgeResult(
        scores=[CriterionScore(criterion="goal_progress", score=low, reason="r")],
        goal_reached=True,
        violations=[],
        overall=overall,
        summary="s",
    )


def test_personas_load() -> None:
    ids = [p.id for p in load_personas()]
    assert len(ids) == len(set(ids)) >= 6
    assert "cricket" in get_persona("skeptical_tester").behavior


def test_pass_rule() -> None:
    assert passed(judge(4)) and not passed(judge(3)) and not passed(judge(5, low=2))


async def test_simulation_runs_until_caller_hangs_up_and_is_judged() -> None:
    client = FakeAnthropic(
        texts=["Yes, go ahead.", "Are you a human or an AI?", "Okay, bye. [HANG UP]"],
        parsed=[judge(5)],
    )
    agent = FakeLLM(
        [
            Reply("Thanks! We help software companies earn from payments."),
            Reply("I'm an AI assistant from Acme Payments."),
            Reply("No problem, goodbye!"),
        ]
    )
    spoken = []

    async def progress(who: str, text: str) -> None:
        spoken.append((who, text))

    out = await run_simulation(
        profile=PROFILE,
        persona=get_persona("skeptical_tester"),
        agent_llm=agent,
        agent_model="m",
        client=client,
        caller_model="c",
        judge_model="j",
        on_progress=progress,
    )
    assert [w for w, _ in spoken] == ["agent", "caller", "agent", "caller", "agent", "caller", "agent"]
    assert out.engine.state.end_reason == "caller_hung_up"
    assert out.passed is True
    # The caller sees the agent as "user" and itself as "assistant".
    caller_req = client.messages.calls[0]
    assert caller_req["messages"][0]["role"] == "user" and "Priya" in caller_req["messages"][0]["content"]
    assert "Skeptical tester" in caller_req["system"]
    judge_req = client.messages.calls[-1]
    assert judge_req["output_format"] is JudgeResult and "<transcript>" in judge_req["messages"][0]["content"]


async def test_post_call_analysis_uses_profile_schema() -> None:
    client = FakeAnthropic(texts=[analysis_json(fields={"interested": True})])
    rec = CallRecord(
        id="c1",
        agent_id=PROFILE.id,
        agent_version=1,
        agent_name=PROFILE.name,
        transcript=[
            TranscriptEntry(speaker="agent", text="Hi"),
            TranscriptEntry(speaker="caller", text="Hello"),
        ],
    )
    result = await analyze_call(rec, PROFILE, client=client)
    assert result["outcome"] == "callback_scheduled" and result["fields"]["interested"] is True
    sent = client.messages.calls[0]
    schema = sent["output_config"]["format"]["schema"]
    assert "interested" in schema["properties"]["fields"]["properties"]
    assert "AGENT: Hi\nCALLER: Hello" in sent["messages"][0]["content"]
    json.dumps(schema)  # serialisable
