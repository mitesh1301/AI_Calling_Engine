import type {
  AgentDoc,
  CallRecord,
  CallState,
  CallSummary,
  Health,
  SpeechStatus,
  Persona,
  SimulationRun,
  Stats,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public details: { loc: string; msg: string }[] = [],
  ) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail: unknown = res.statusText;
    try {
      detail = (await res.json()).detail;
    } catch {
      /* not JSON */
    }
    if (Array.isArray(detail)) {
      const items = detail as { loc: string; msg: string }[];
      throw new ApiError(items.map((d) => `${d.loc}: ${d.msg}`).join("\n"), res.status, items);
    }
    throw new ApiError(String(detail), res.status);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});
const yaml = (method: string, text: string): RequestInit => ({
  method,
  headers: { "content-type": "text/plain" },
  body: text,
});

export const api = {
  health: () => request<Health>("/api/health"),
  stats: () => request<Stats>("/api/stats"),
  speech: () => request<SpeechStatus>("/api/speech"),

  agents: () => request<AgentDoc[]>("/api/agents"),
  agent: (id: string) => request<AgentDoc>(`/api/agents/${id}`),
  agentYaml: (id: string) => request<{ yaml: string }>(`/api/agents/${id}/yaml`),
  agentPrompt: (id: string) => request<{ system_prompt: string; tools: unknown[] }>(`/api/agents/${id}/prompt`),
  agentVersions: (id: string) =>
    request<{ version: number; note: string; created_at: string }[]>(`/api/agents/${id}/versions`),
  validateAgent: (text: string) => request<{ ok: boolean; id: string }>("/api/agents/validate", yaml("POST", text)),
  createAgent: (text: string) => request<AgentDoc>("/api/agents", yaml("POST", text)),
  updateAgent: (id: string, text: string) => request<AgentDoc>(`/api/agents/${id}`, yaml("PUT", text)),
  deleteAgent: (id: string) => request<void>(`/api/agents/${id}`, { method: "DELETE" }),

  startCall: (agent_id: string, direction: string, contact: Record<string, string>, channel = "text") =>
    request<{ call_id: string; opening: string; model: string; agent_name: string; state: CallState }>(
      "/api/sessions",
      json({ agent_id, direction, contact, channel }),
    ),
  calls: (agentId?: string) => request<CallSummary[]>(`/api/calls${agentId ? `?agent_id=${agentId}` : ""}`),
  call: (id: string) => request<CallRecord>(`/api/calls/${id}`),
  reanalyze: (id: string) => request<CallRecord>(`/api/calls/${id}/analyze`, { method: "POST" }),

  personas: () => request<{ personas: Persona[]; criteria: Record<string, string> }>("/api/personas"),
  startSimulation: (agent_id: string, persona_id: string, max_caller_turns: number) =>
    request<{ id: string }>("/api/simulations", json({ agent_id, persona_id, max_caller_turns })),
  simulations: (agentId?: string) =>
    request<SimulationRun[]>(`/api/simulations${agentId ? `?agent_id=${agentId}` : ""}`),
  simulation: (id: string) => request<SimulationRun>(`/api/simulations/${id}`),
};

export function callSocketUrl(callId: string, kind: "ws" | "voice" = "ws"): string {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${window.location.host}/api/sessions/${callId}/${kind}`;
}
