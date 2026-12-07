import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mongomock_motor import AsyncMongoMockClient

from app.core import db as dbmod
from app.main import create_app
from app.services.sessions import SessionManager

from .fakes import FakeLLM, Reply


@pytest.fixture
def client():
    mock_db = AsyncMongoMockClient()["test"]
    dbmod.set_db(mock_db)
    app = create_app(connect_db=False)
    analyzed: list[str] = []

    async def fake_analyzer(rec, profile) -> dict[str, Any]:
        analyzed.append(rec.id)
        return {"summary": "ok", "goal_achieved": True}

    script = [
        Reply(
            "Great, what does your company sell?", tools=[("update_call_state", {"stage": "confirm_context"})]
        ),
        Reply(""),
        Reply(
            "Perfect, I've booked a specialist for tomorrow at 3. Have a great day!",
            tools=[
                ("schedule_callback", {"time_window": "Tomorrow 3pm"}),
                ("end_call", {"reason": "callback_scheduled", "summary": "booked"}),
            ],
        ),
    ]
    app.state.sessions = SessionManager(
        dbmod.get_db, llm_factory=lambda: FakeLLM(script), analyzer=fake_analyzer
    )
    with TestClient(app) as c:
        c.analyzed = analyzed  # type: ignore[attr-defined]
        yield c
    dbmod.set_db(None)


def test_domains_are_seeded_and_listed(client: TestClient) -> None:
    agents = client.get("/api/agents").json()
    ids = {a["id"] for a in agents}
    assert {"fintech-partnerships", "clinic-appointments"} <= ids
    prompt = client.get("/api/agents/fintech-partnerships/prompt").json()
    assert "Call stages" in prompt["system_prompt"] and prompt["tools"]


def test_edit_agent_creates_new_version_and_validates(client: TestClient) -> None:
    y = client.get("/api/agents/clinic-appointments/yaml").json()["yaml"]
    assert y.startswith("# A second domain")  # the author's YAML, comments included
    r = client.put(
        "/api/agents/clinic-appointments",
        content=y.replace("name: Clinic", "name: My Clinic"),
        headers={"content-type": "text/plain"},
    )
    assert r.status_code == 200 and r.json()["version"] == 2
    assert [v["version"] for v in client.get("/api/agents/clinic-appointments/versions").json()] == [2, 1]
    bad = client.post(
        "/api/agents/validate", content="id: x\nname: y", headers={"content-type": "text/plain"}
    )
    assert bad.status_code == 422 and isinstance(bad.json()["detail"], list)
    assert client.post("/api/agents", content=y, headers={"content-type": "text/plain"}).status_code == 409


def test_text_call_over_websocket(client: TestClient) -> None:
    r = client.post(
        "/api/sessions", json={"agent_id": "fintech-partnerships", "contact": {"first_name": "Rahul"}}
    )
    assert r.status_code == 201
    call = r.json()
    assert call["opening"].startswith("Hi Rahul")

    with client.websocket_connect(f"/api/sessions/{call['call_id']}/ws") as ws:
        ws.send_json({"type": "caller_text", "text": "Sure, go ahead."})
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "turn_complete":
                break
        assert ev["text"] == "Great, what does your company sell?" and not ev["ended"]
        assert any(e["type"] == "tool_call" for e in events)

        ws.send_json({"type": "caller_text", "text": "Tomorrow at 3 is fine."})
        while (ev := ws.receive_json())["type"] != "call_ended":
            pass
        assert ev["reason"] == "callback_scheduled"

    # The record is stored, and analysis ran after the call ended.
    for _ in range(20):
        rec = client.get(f"/api/calls/{call['call_id']}").json()
        if rec.get("analysis"):
            break
        asyncio.run(asyncio.sleep(0.05))
    assert rec["status"] == "completed"
    assert rec["state"]["end_reason"] == "callback_scheduled"
    assert [t["speaker"] for t in rec["transcript"] if t["speaker"] in ("agent", "caller")] == [
        "agent",
        "caller",
        "agent",
        "caller",
        "agent",
    ]
    assert rec["analysis"] == {"summary": "ok", "goal_achieved": True}
    listed = client.get("/api/calls").json()
    assert listed[0]["id"] == call["call_id"]
    assert client.get("/api/stats").json()["calls"] == 1


def test_hangup_and_unknown_call(client: TestClient) -> None:
    call = client.post("/api/sessions", json={"agent_id": "clinic-appointments"}).json()
    with client.websocket_connect(f"/api/sessions/{call['call_id']}/ws") as ws:
        ws.send_json({"type": "hangup"})
        assert ws.receive_json() == {"type": "call_ended", "reason": "caller_hung_up"}
    with client.websocket_connect("/api/sessions/nope/ws") as ws:
        assert ws.receive_json()["type"] == "error"
    assert client.post("/api/sessions", json={"agent_id": "missing"}).status_code == 404


def test_personas_endpoint(client: TestClient) -> None:
    data = client.get("/api/personas").json()
    assert "skeptical_tester" in {p["id"] for p in data["personas"]}
    assert "graceful_close" in data["criteria"]
