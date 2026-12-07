"""Agent Profile: everything domain-specific about an agent.

A new domain = a new profile (YAML in `domains/`, or created in the UI) plus its knowledge.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ToolName = Literal[
    "update_call_state",
    "schedule_callback",
    "transfer_to_human",
    "send_details",
    "add_to_do_not_call",
    "end_call",
]

ALL_TOOLS: list[str] = list(ToolName.__args__)  # type: ignore[attr-defined]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Persona(_Model):
    agent_name: str
    company: str
    role: str = "virtual assistant"
    tone: str = "warm, concise and professional"
    disclose_ai: Literal["opening", "when_asked"] = "opening"


class Goal(_Model):
    primary: str
    success_criteria: str = ""


class Stage(_Model):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    goal: str
    collect: list[str] = []
    exit_when: str | None = None


class Objection(_Model):
    when: str
    answer: str


class Guardrails(_Model):
    off_topic: str = (
        "Briefly acknowledge the question, say it is outside what you can help with on this call, "
        "and steer back to the purpose of the call. Vary your wording every time."
    )
    max_deflections: int = Field(default=3, ge=1, le=10)
    respect_preferences: bool = True
    never: list[str] = []


class FAQ(_Model):
    q: str
    a: str


class Knowledge(_Model):
    # inline: the whole knowledge base goes into the (cached) system prompt.
    # search: chunks are retrieved with a search tool (milestone M3).
    mode: Literal["inline", "search"] = "inline"
    facts: str = ""
    faq: list[FAQ] = []


class LLMConfig(_Model):
    model: str | None = None  # None = DEFAULT_LLM_MODEL from settings
    effort: Literal["low", "medium", "high"] = "low"
    # "off" turns thinking off where the model allows it (Haiku 5.5, Sonnet 5.5); Opus 5.5 always thinks.
    thinking: Literal["adaptive", "off"] = "adaptive"
    max_tokens: int = Field(default=2048, ge=256, le=16000)


class STTConfig(_Model):
    # "auto" uses the default for SPEECH_PROFILE. Otherwise: moonshine or faster_whisper.
    provider: str = "auto"
    # Engine model: tiny or base for moonshine; tiny.en, base.en, small.en for faster_whisper.
    # None = profile default. With provider auto, a model name picks its engine.
    model: str | None = None
    # Names and terms the recogniser should expect (company and product names).
    custom_vocabulary: list[str] = []


class TTSConfig(_Model):
    # "auto" uses the default for SPEECH_PROFILE. Otherwise: piper, kokoro, macos.
    provider: str = "auto"
    # Voice for an explicitly chosen provider.
    voice: str | None = None
    # Voice per provider, used whichever provider ends up speaking,
    # e.g. {piper: en_US-lessac-medium, kokoro: af_heart, macos: Veena}.
    voices: dict[str, str] = {}
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class CallRules(_Model):
    max_duration_s: int = Field(default=300, ge=30)
    max_turns: int = Field(default=40, ge=4)
    silence_timeout_s: int = Field(default=8, ge=2)
    # Voice turn-taking: how long the caller must pause before the agent answers.
    end_of_turn_silence_ms: int = Field(default=700, ge=200, le=3000)
    # Let the caller interrupt (barge in on) the agent while it is speaking.
    allow_interruptions: bool = True
    voicemail: Literal["leave_message", "hang_up"] = "leave_message"
    voicemail_message: str = ""


class OutcomeField(_Model):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    type: Literal["boolean", "string", "number", "string_list", "enum"]
    description: str = ""
    options: list[str] | None = None

    @model_validator(mode="after")
    def _enum_needs_options(self) -> "OutcomeField":
        if self.type == "enum" and not self.options:
            raise ValueError(f"outcome field '{self.name}': type enum needs options")
        return self


class AgentProfile(_Model):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}$", description="Slug, e.g. fintech-partnerships")
    name: str
    domain: str
    description: str = ""
    language: str = "en"
    persona: Persona
    goal: Goal
    # Templates; placeholders like {{contact.first_name|there}} and {{persona.agent_name}}.
    opening: str = Field(description="First line on an outbound call, after the callee answers")
    inbound_greeting: str = Field(default="", description="First line when someone calls in")
    closing: str = "Thank you for your time. Have a great day!"
    stages: list[Stage] = Field(min_length=1)
    objections: list[Objection] = []
    guardrails: Guardrails = Guardrails()
    knowledge: Knowledge = Knowledge()
    tools: list[ToolName] = Field(default_factory=lambda: list(ALL_TOOLS))
    llm: LLMConfig = LLMConfig()
    stt: STTConfig = STTConfig()
    tts: TTSConfig = TTSConfig()
    call_rules: CallRules = CallRules()
    outcome_fields: list[OutcomeField] = []
    contact_fields: list[str] = Field(
        default_factory=lambda: ["first_name", "company"],
        description="Contact fields the UI asks for when starting a test call",
    )
    sample_contact: dict[str, str] = Field(
        default_factory=dict, description="Example contact used by the test console and the simulator"
    )

    @field_validator("tools")
    @classmethod
    def _end_call_required(cls, tools: list[str]) -> list[str]:
        if "end_call" not in tools:
            raise ValueError("tools must include end_call")
        return list(dict.fromkeys(tools))

    @model_validator(mode="after")
    def _unique_ids(self) -> "AgentProfile":
        ids = [s.id for s in self.stages]
        if len(ids) != len(set(ids)):
            raise ValueError("stage ids must be unique")
        names = [f.name for f in self.outcome_fields]
        if len(names) != len(set(names)):
            raise ValueError("outcome field names must be unique")
        return self

    def stage(self, stage_id: str) -> Stage | None:
        return next((s for s in self.stages if s.id == stage_id), None)

    def next_stage(self, stage_id: str) -> Stage | None:
        ids = [s.id for s in self.stages]
        if stage_id in ids and ids.index(stage_id) + 1 < len(ids):
            return self.stages[ids.index(stage_id) + 1]
        return None
