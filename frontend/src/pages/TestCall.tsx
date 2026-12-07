import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, callSocketUrl } from "../api";
import { StatePanel } from "../components/StatePanel";
import { EndReason, Transcript } from "../components/Transcript";
import { label, ms, useLoad } from "../hooks";
import type { CallEvent, CallState, TranscriptEntry } from "../types";

const QUICK_REPLIES = [
  "Yes, go ahead.",
  "I'm busy right now.",
  "Are you a human or an AI?",
  "How's the weather over there?",
  "I don't want to talk to a human.",
  "Not interested, please don't call again.",
];

type Phase = "setup" | "live" | "ended";

export default function TestCall() {
  const [params, setParams] = useSearchParams();
  const { data: agents, error: loadError } = useLoad(api.agents);
  const agentId = params.get("agent") ?? agents?.[0]?.id ?? "";
  const agent = agents?.find((a) => a.id === agentId);

  const [direction, setDirection] = useState<"outbound" | "inbound">("outbound");
  const [contact, setContact] = useState<Record<string, string>>({});
  const [phase, setPhase] = useState<Phase>("setup");
  const [callId, setCallId] = useState<string | null>(null);
  const [model, setModel] = useState("");
  const [entries, setEntries] = useState<TranscriptEntry[]>([]);
  const [streaming, setStreaming] = useState<string | undefined>(undefined);
  const [state, setState] = useState<CallState | null>(null);
  const [endReason, setEndReason] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const ws = useRef<WebSocket | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Prefill the contact form from the agent's sample contact.
  useEffect(() => {
    if (agent) setContact({ ...Object.fromEntries(agent.profile.contact_fields.map((f) => [f, ""])), ...agent.profile.sample_contact });
  }, [agent?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => ws.current?.close(), []);

  const latencies = useMemo(
    () => entries.map((e) => e.metrics?.first_text_ms).filter((v): v is number => v != null).sort((a, b) => a - b),
    [entries],
  );

  const now = () => new Date().toISOString();

  function onEvent(ev: CallEvent) {
    switch (ev.type) {
      case "agent_delta":
        setStreaming((s) => (s ?? "") + ev.text);
        break;
      case "tool_call":
        setEntries((es) => [
          ...es,
          { speaker: "tool", tool: ev.name, text: ev.result, at: now(), data: { input: ev.input } },
        ]);
        break;
      case "state":
        setState(ev.state);
        break;
      case "turn_complete":
        setStreaming(undefined);
        setEntries((es) => [...es, { speaker: "agent", text: ev.text, at: now(), metrics: ev.metrics }]);
        setBusy(false);
        setTimeout(() => inputRef.current?.focus(), 0);
        break;
      case "call_ended":
        setEndReason(ev.reason);
        setPhase("ended");
        setBusy(false);
        setEntries((es) => [...es, { speaker: "event", text: `Call ended: ${label(ev.reason)}`, at: now() }]);
        ws.current?.close();
        break;
      case "error":
        setError(ev.message);
        setStreaming(undefined);
        setBusy(false);
        break;
    }
  }

  async function start() {
    setError(null);
    try {
      const res = await api.startCall(agentId, direction, contact);
      setCallId(res.call_id);
      setModel(res.model);
      setState(res.state);
      setEndReason(null);
      setEntries([
        { speaker: "event", text: `${direction === "outbound" ? "Outbound" : "Inbound"} call connected`, at: now() },
        { speaker: "agent", text: res.opening, at: now() },
      ]);
      const sock = new WebSocket(callSocketUrl(res.call_id));
      sock.onmessage = (m) => onEvent(JSON.parse(m.data));
      sock.onclose = () => setBusy(false);
      ws.current = sock;
      setPhase("live");
      setTimeout(() => inputRef.current?.focus(), 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  function send(text: string) {
    const t = text.trim();
    if (!t || busy || phase !== "live" || ws.current?.readyState !== WebSocket.OPEN) return;
    setEntries((es) => [...es, { speaker: "caller", text: t, at: now() }]);
    setInput("");
    setBusy(true);
    setStreaming("");
    setError(null);
    ws.current.send(JSON.stringify({ type: "caller_text", text: t }));
  }

  function hangup() {
    ws.current?.send(JSON.stringify({ type: "hangup" }));
  }

  function reset() {
    ws.current?.close();
    setPhase("setup");
    setEntries([]);
    setState(null);
    setCallId(null);
    setError(null);
  }

  if (loadError) return <div className="error-box">{loadError}</div>;
  if (!agents) return <p className="muted">Loading…</p>;
  if (agents.length === 0) return <p>No agents yet. <Link to="/agents">Create one</Link>.</p>;

  return (
    <div>
      <div className="page-head">
        <h1>Test call</h1>
        <p className="muted">
          Text-mode call: you play the {direction === "outbound" ? "person being called" : "caller"}. Voice in the
          browser arrives in milestone M2; the engine is the same.
        </p>
      </div>

      {phase === "setup" ? (
        <div className="card narrow">
          <label>
            Agent
            <select value={agentId} onChange={(e) => setParams({ agent: e.target.value })}>
              {agents.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.profile.name} (v{a.version})
                </option>
              ))}
            </select>
          </label>
          <div className="segmented">
            {(["outbound", "inbound"] as const).map((d) => (
              <button key={d} className={direction === d ? "active" : ""} onClick={() => setDirection(d)}>
                {d === "outbound" ? "Outbound (agent calls you)" : "Inbound (you call the agent)"}
              </button>
            ))}
          </div>
          {direction === "outbound" && agent && (
            <fieldset>
              <legend>Contact details the agent knows</legend>
              {Object.keys(contact).map((f) => (
                <label key={f}>
                  {label(f)}
                  <input value={contact[f]} onChange={(e) => setContact({ ...contact, [f]: e.target.value })} />
                </label>
              ))}
            </fieldset>
          )}
          {error && <div className="error-box">{error}</div>}
          <button className="primary big" onClick={start} disabled={!agentId}>
            📞 Start call
          </button>
        </div>
      ) : (
        <div className="call-layout">
          <div className="card call-main">
            <div className="row space call-bar">
              <div>
                <b>{agent?.profile.name}</b> <span className="muted">· {model}</span>
              </div>
              {phase === "live" ? (
                <button className="danger" onClick={hangup}>
                  Hang up
                </button>
              ) : (
                <div className="row">
                  <EndReason reason={endReason} />
                  {callId && <Link to={`/calls/${callId}`}>View call record →</Link>}
                  <button onClick={reset}>New call</button>
                </div>
              )}
            </div>
            <Transcript entries={entries} streaming={streaming} autoScroll />
            {error && <div className="error-box">{error}</div>}
            {phase === "live" && (
              <>
                <form
                  className="composer"
                  onSubmit={(e) => {
                    e.preventDefault();
                    send(input);
                  }}
                >
                  <input
                    ref={inputRef}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    placeholder={busy ? "Agent is speaking…" : "Say something…"}
                    disabled={busy}
                  />
                  <button className="primary" disabled={busy || !input.trim()}>
                    Send
                  </button>
                </form>
                <div className="chips">
                  {QUICK_REPLIES.map((q) => (
                    <button key={q} className="chip" onClick={() => send(q)} disabled={busy}>
                      {q}
                    </button>
                  ))}
                </div>
              </>
            )}
          </div>
          <div className="card call-side">
            {state && agent && (
              <StatePanel state={state} stages={agent.profile.stages} maxDeflections={agent.profile.guardrails?.max_deflections} />
            )}
            <h4>Latency (first agent words)</h4>
            {latencies.length ? (
              <p>
                median {ms(latencies[Math.floor(latencies.length / 2)])} · max {ms(latencies[latencies.length - 1])}
              </p>
            ) : (
              <p className="muted">Measured per turn once you reply.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
