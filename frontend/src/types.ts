export interface Stage {
  id: string;
  goal: string;
  collect: string[];
  exit_when?: string | null;
}

export interface AgentProfile {
  id: string;
  name: string;
  domain: string;
  description: string;
  language: string;
  persona: { agent_name: string; company: string; role: string; tone: string; disclose_ai: string };
  goal: { primary: string; success_criteria: string };
  stages: Stage[];
  guardrails: { max_deflections: number; never: string[] };
  tools: string[];
  llm: { model: string | null; effort: string; thinking: string; max_tokens: number };
  call_rules?: { silence_timeout_s: number; end_of_turn_silence_ms: number; allow_interruptions: boolean };
  stt: { provider: string; model: string | null };
  tts: { provider: string; voice: string | null };
  contact_fields: string[];
  sample_contact: Record<string, string>;
}

export interface AgentDoc {
  id: string;
  version: number;
  created_at: string;
  updated_at: string;
  profile: AgentProfile;
}

export interface TurnMetrics {
  llm_calls: number;
  first_text_ms: number | null;
  total_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  // voice calls only
  stt_ms?: number | null;
  tts_first_audio_ms?: number | null;
  voice_latency_ms?: number | null;
}

export type Speaker = "agent" | "caller" | "tool" | "event";

export interface TranscriptEntry {
  speaker: Speaker;
  text: string;
  at: string;
  tool?: string | null;
  data?: { input?: unknown; is_error?: boolean } | null;
  metrics?: TurnMetrics | null;
}

export interface CallState {
  stage: string;
  fields: Record<string, string>;
  caller_preferences: string[];
  deflections: number;
  callback: { time_window: string; notes?: string } | null;
  transfer: { reason: string } | null;
  details_sent: { channel: string; destination?: string }[];
  do_not_call: boolean;
  ended: boolean;
  end_reason: string | null;
  end_summary: string | null;
  caller_turns: number;
}

export interface CallAnalysis {
  summary: string;
  outcome: string;
  goal_achieved: boolean;
  caller_sentiment: string;
  next_step: string | null;
  objections: string[];
  fields: Record<string, unknown>;
  agent_issues: string[];
}

export interface CallRecord {
  id: string;
  agent_id: string;
  agent_version: number;
  agent_name: string;
  channel: string;
  direction: string;
  contact: Record<string, string>;
  status: string;
  started_at: string;
  ended_at: string | null;
  duration_s: number | null;
  model: string;
  transcript: TranscriptEntry[];
  state: CallState | null;
  analysis: CallAnalysis | null;
  analysis_error: string | null;
}

export interface CallSummary {
  id: string;
  agent_id: string;
  agent_name: string;
  agent_version: number;
  channel: string;
  direction: string;
  contact: Record<string, string>;
  status: string;
  started_at: string;
  duration_s: number | null;
  state?: { end_reason: string | null };
  analysis?: { summary?: string; goal_achieved?: boolean };
}

export interface Persona {
  id: string;
  name: string;
  description: string;
  behavior: string;
  success_hint: string;
}

export interface JudgeResult {
  scores: { criterion: string; score: number; reason: string }[];
  goal_reached: boolean;
  violations: string[];
  overall: number;
  summary: string;
}

export interface SimulationRun {
  id: string;
  agent_id: string;
  agent_name: string;
  agent_version: number;
  persona_id: string;
  persona_name: string;
  status: "running" | "completed" | "failed";
  created_at: string;
  transcript?: TranscriptEntry[];
  state?: CallState;
  judge?: JudgeResult | null;
  passed?: boolean | null;
  error?: string;
  call_id?: string;
  duration_s?: number;
}

export interface Health {
  status: string;
  db: { ok: boolean; error: string | null; name: string };
  llm: { provider: string; default_model: string; credentials_configured: boolean | null };
}

export interface Stats {
  agents: number;
  calls: number;
  calls_by_channel: Record<string, number>;
  goal_achieved: number;
  end_reasons: Record<string, number>;
  simulations: number;
  simulations_passed: number;
}

// WebSocket events from /api/sessions/{id}/ws
export type CallEvent =
  | { type: "agent_delta"; text: string }
  | { type: "tool_call"; name: string; input: unknown; result: string }
  | { type: "state"; state: CallState }
  | { type: "turn_complete"; text: string; ended: boolean; end_reason: string | null; metrics: TurnMetrics }
  | { type: "call_ended"; reason: string | null }
  | { type: "error"; message: string; fatal?: boolean };

// Extra events on the voice WebSocket /api/sessions/{id}/voice (on top of CallEvent)
export type VoiceEvent =
  | CallEvent
  | { type: "status"; status: string; message?: string }
  | { type: "ready"; stt: string; tts: string; vad: string; notes: string[] }
  | { type: "vad"; speaking: boolean }
  | { type: "caller_transcript"; text: string; typed: boolean }
  | { type: "agent_audio_start"; seq: number }
  | { type: "agent_audio_end"; seq: number; chunks: number }
  | { type: "interrupt"; heard: string }
  | { type: "agent_line"; text: string }
  | { type: "turn_metrics"; metrics: TurnMetrics };

export interface SpeechStatus {
  profile: string;
  defaults: { stt: string; stt_model: string; tts: string };
  installed: Record<string, boolean>;
  vad: string;
  ready: boolean;
  models_dir: string;
}
