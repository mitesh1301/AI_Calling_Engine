"""Test-console calls: start a call over REST, then talk over a WebSocket.

WebSocket protocol (JSON messages)
  client -> server: {"type": "caller_text", "text": "..."} | {"type": "hangup"}
  server -> client: {"type": "agent_delta", "text"}  streamed agent words
                    {"type": "tool_call", "name", "input", "result"}
                    {"type": "state", "state"}
                    {"type": "turn_complete", "text", "ended", "metrics"}
                    {"type": "call_ended", "reason"}
                    {"type": "error", "message"}
"""

import logging
from typing import Any, Literal

import anthropic
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from app.api.deps import sessions
from app.repositories.agents import AgentNotFound
from app.services.sessions import SessionManager, SessionNotFound

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class StartCall(BaseModel):
    agent_id: str
    direction: Literal["outbound", "inbound"] = "outbound"
    contact: dict[str, str] = {}


@router.post("", status_code=201)
async def start_call(body: StartCall, mgr: SessionManager = Depends(sessions)) -> dict[str, Any]:
    try:
        s = await mgr.create(body.agent_id, body.direction, body.contact)
    except AgentNotFound:
        raise HTTPException(404, f"Agent '{body.agent_id}' not found") from None
    return {
        "call_id": s.id,
        "agent_id": s.profile.id,
        "agent_name": s.profile.name,
        "model": s.record.model,
        "opening": s.engine.transcript[-1].text,
        "state": s.engine.state.model_dump(),
    }


def _error_message(e: Exception) -> str:
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude rejected the credentials. Check ANTHROPIC_API_KEY (or AWS settings for Bedrock)."
    if isinstance(e, anthropic.NotFoundError):
        return "Model not found or not enabled for your account. Check the agent's llm.model."
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited by the Claude API. Wait a moment and resend."
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API error {e.status_code}: {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check your internet connection."
    return f"{type(e).__name__}: {e}"


@router.websocket("/{call_id}/ws")
async def call_socket(websocket: WebSocket, call_id: str) -> None:
    mgr: SessionManager = websocket.app.state.sessions
    await websocket.accept()
    try:
        mgr.get(call_id)
    except SessionNotFound:
        await websocket.send_json({"type": "error", "message": "Call not found or already ended"})
        await websocket.close()
        return

    async def emit(event: dict[str, Any]) -> None:
        await websocket.send_json(event)

    try:
        while True:
            msg = await websocket.receive_json()
            kind = msg.get("type")
            if kind == "hangup":
                await mgr.hangup(call_id)
                await emit({"type": "call_ended", "reason": "caller_hung_up"})
                break
            if kind != "caller_text" or not str(msg.get("text", "")).strip():
                await emit({"type": "error", "message": "Send {type: caller_text, text} or {type: hangup}"})
                continue
            try:
                result = await mgr.caller_turn(call_id, str(msg["text"]), emit)
            except Exception as e:
                log.exception("turn failed on call %s", call_id)
                await emit({"type": "error", "message": _error_message(e)})
                continue
            await emit({"type": "turn_complete", **result})
            if result["ended"]:
                await emit({"type": "call_ended", "reason": result["end_reason"]})
                break
    except WebSocketDisconnect:
        # Browser closed the tab mid-call: treat as hang-up.
        try:
            await mgr.hangup(call_id)
        except SessionNotFound:
            pass
        return
    await websocket.close()
