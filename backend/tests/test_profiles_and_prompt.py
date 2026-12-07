from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agent.prompt_builder import build_call_context, build_state_note, build_system_prompt
from app.agent.templating import render
from app.analysis.post_call import outcome_schema
from app.models.agent_profile import AgentProfile
from app.models.call import CallState
from app.repositories.agents import profile_from_yaml, profile_to_yaml

DOMAINS = Path(__file__).resolve().parents[2] / "domains"


def load(name: str) -> AgentProfile:
    return profile_from_yaml((DOMAINS / f"{name}.yaml").read_text())


@pytest.mark.parametrize("path", sorted(DOMAINS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_domain_template_is_valid(path: Path) -> None:
    profile = profile_from_yaml(path.read_text())
    assert profile.id == path.stem
    # Round-trips through YAML unchanged.
    assert profile_from_yaml(profile_to_yaml(profile)) == profile


def test_render_placeholders_and_defaults() -> None:
    ctx = {"contact": {"first_name": "Rahul"}, "persona": {"agent_name": "Priya"}}
    assert (
        render("Hi {{contact.first_name|there}}, I'm {{persona.agent_name}}.", ctx) == "Hi Rahul, I'm Priya."
    )
    assert (
        render("Hi {{contact.first_name|there}}, from {{contact.company}}.", {"contact": {}})
        == "Hi there, from."
    )
    assert render("{{__class__}}{{contact.__dict__}}x", ctx) == "x"
    assert render("{{agent.__class__}}{{agent._x}}y", {"agent": object()}) == "y"


def test_opening_renders_without_contact() -> None:
    p = load("fintech-partnerships")
    text = render(p.opening, {"contact": {}, "persona": p.persona.model_dump()})
    assert text.startswith("Hi there, this is Priya")
    assert "your company's website" in text


def test_system_prompt_contains_profile_and_no_per_call_data() -> None:
    p = load("fintech-partnerships")
    prompt = build_system_prompt(p)
    for s in p.stages:
        assert s.id in prompt
    assert "recurring commission" in prompt
    assert "AI" in prompt and "Never claim to be human" in prompt
    assert "quote specific commission percentages" in prompt
    # Stable across calls so it can be cached: no contact data or clock time.
    assert "Rahul" not in prompt and "TableTap" not in prompt


def test_call_context_and_state_note() -> None:
    p = load("fintech-partnerships")
    ctx = build_call_context(p, "outbound", {"first_name": "Rahul"}, "Monday")
    assert "first_name=Rahul" in ctx and "Outbound" in ctx
    state = CallState(
        stage="qualify",
        fields={"approx_clients": "200"},
        deflections=3,
        caller_preferences=["no human callback"],
    )
    note = build_state_note(p, state, elapsed_s=260)
    assert "Current stage: qualify" in note
    assert "current_payment_setup" in note  # still to collect
    assert "Deflection limit reached" in note
    assert "no human callback" in note
    assert "wrap up" in note  # 260s of 300s


def test_profile_validation_errors() -> None:
    data = load("fintech-partnerships").model_dump()
    data["tools"] = ["update_call_state"]
    with pytest.raises(ValidationError, match="end_call"):
        AgentProfile.model_validate(data)
    data = load("fintech-partnerships").model_dump()
    data["stages"].append(data["stages"][0])
    with pytest.raises(ValidationError, match="unique"):
        AgentProfile.model_validate(data)


def test_outcome_schema_is_strict_json_schema() -> None:
    schema = outcome_schema(load("fintech-partnerships"))
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    fields = schema["properties"]["fields"]
    assert fields["additionalProperties"] is False
    assert set(fields["required"]) == {
        "interested",
        "business_type",
        "approx_clients",
        "current_payment_setup",
        "callback_time",
        "next_step",
    }
    assert fields["properties"]["next_step"]["anyOf"][0]["enum"][0] == "specialist_callback"
