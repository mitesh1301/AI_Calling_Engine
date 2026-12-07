"""Call records, transcripts and live call state."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Speaker = Literal["agent", "caller", "tool", "event"]
EndReason = Literal[
    "goal_achieved",
    "callback_scheduled",
    "details_sent",
    "not_interested",
    "wrong_person",
    "do_not_call",
    "transferred",
    "caller_hung_up",
    "voicemail",
    "max_duration",
    "no_response",
    "error",
    "other",
]


def utcnow() -> datetime:
    return datetime.now(UTC)


class TurnMetrics(BaseModel):
    llm_calls: int = 0
    first_text_ms: float | None = None  # time from caller turn to the first agent text (what TTS waits for)
    total_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # Voice calls only
    stt_ms: float | None = None  # speech-to-text time for the caller's utterance
    tts_first_audio_ms: float | None = None  # first agent text -> first audio ready
    voice_latency_ms: float | None = None  # caller stops speaking -> agent audio starts


class TranscriptEntry(BaseModel):
    speaker: Speaker
    text: str
    at: datetime = Field(default_factory=utcnow)
    tool: str | None = None
    data: dict[str, Any] | None = None
    metrics: TurnMetrics | None = None


class CallState(BaseModel):
    stage: str
    fields: dict[str, str] = {}
    caller_preferences: list[str] = []
    deflections: int = 0
    callback: dict[str, Any] | None = None
    transfer: dict[str, Any] | None = None
    details_sent: list[dict[str, Any]] = []
    do_not_call: bool = False
    ended: bool = False
    end_reason: EndReason | None = None
    end_summary: str | None = None
    caller_turns: int = 0


class CallRecord(BaseModel):
    id: str
    agent_id: str
    agent_version: int
    agent_name: str
    channel: Literal["text", "web_voice", "simulation", "phone"] = "text"
    direction: Literal["outbound", "inbound"] = "outbound"
    contact: dict[str, str] = {}
    status: Literal["in_progress", "completed", "failed"] = "in_progress"
    started_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = None
    duration_s: float | None = None
    model: str = ""
    transcript: list[TranscriptEntry] = []
    state: CallState | None = None
    analysis: dict[str, Any] | None = None
    analysis_error: str | None = None
