import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, callSocketUrl } from "../api";
import { StatePanel } from "../components/StatePanel";
import { EndReason, Transcript } from "../components/Transcript";
import { label, ms, useLoad } from "../hooks";
import type { CallState, TranscriptEntry, VoiceEvent } from "../types";
import { VoiceClient, type VoiceStatus } from "../voice";

const QUICK_REPLIES = [
  "Yes, go ahead.",
  "I'm busy right now.",
  "Are you a human or an AI?",
  "How's the weather over there?",
  "I don't want to talk to a human.",
  "Not interested, please don't call again.",
];

const STATUS_TEXT: Record<VoiceStatus, string> = {
  connecting: "Connecting…",
  loading: "Loading speech models…",
  listening: "Listening — go ahead and speak",
  user_speaking: "You're speaking…",
  transcribing: "Transcribing…",
  thinking: "Thinking…",
  agent_speaking: "Agent speaking — talk to interrupt",
  ended: "Call ended",
};

type Phase = "setup" | "live" | "ended";
type Mode = "text" | "voice";

export default function TestCall() {
  const [params, setParams] = useSearchParams();
  const { data: agents, error: loadError } = useLoad(api.agents);
  const { data: speech } = useLoad(api.speech);
  const agentId = params.get("agent") ?? agents?.[0]?.id ?? "";
  const agent = agents?.find((a) => a.id === agentId);
  const mode: Mode = params.get("mode") === "voice" ? "voice" : "text";
  const setMode = (m: Mode) => {
    const next = new URLSearchParams(params);
    next.set("mode", m);
    setParams(next);
  };

  const [direction, setDirection] = useState<"outbound" | "inbound">("outbound");
  const [contact, setContact] = useState<Record<string, string>>({});
  const [phase, setPhase] = useState<Phase>("setup");
  const [callMode, setCallMode] = useState<Mode>("text");
  const [callId, setCallId] = useState<string | null>(null);
  const [model, setModel] = useState("");
  const [entries, setEntries] = useState<TranscriptEntry[]>([]);
  const [streaming, setStreaming] = useState<string | undefined>(undefined);
  const [state, setState] = useState<CallState | null>(null);
  const [endReason, setEndReason] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [starting, setStarting] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>("connecting");
  const [voiceInfo, setVoiceInfo] = useState<{ stt: string; tts: string; vad: string; notes: string[] } | null>(null);
  const [muted, setMuted] = useState(false);
  const ws = useRef<WebSocket | null>(null);
  const voice = useRef<VoiceClient | null>(null);
  const levelBar = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Prefill the contact form from the agent's sample contact.
  useEffect(() => {
    if (agent) setContact({ ...Object.fromEntries(agent.profile.contact_fields.map((f) => [f, ""])), ...agent.profile.sample_contact });
  }, [agent?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(
    () => () => {
      ws.current?.close();
      voice.current?.close();
    },
    [],
  );

  const latencies = useMemo(() => {
    const key = callMode === "voice" ? "voice_latency_ms" : "first_text_ms";
    return entries
      .map((e) => e.metrics?.[key])
      .filter((v): v is number => v != null)
      .sort((a, b) => a - b);
  }, [entries, callMode]);

  const now = () => new Date().toISOString();

  function onEvent(ev: VoiceEvent) {
    switch (ev.type) {
      case "caller_transcript":
        setEntries((es) => [...es, { speaker: "caller", text: ev.text, at: now() }]);
        setStreaming("");
        break;
      case "agent_delta":
        setStreaming((s) => (s ?? "") + ev.text);
        break;
      case "agent_line":
        setEntries((es) => [...es, { speaker: "agent", text: ev.text, at: now() }]);
        break;
      case "interrupt":
        setEntries((es) => [...es, { speaker: "event", text: "You interrupted the agent", at: now() }]);
        break;
      case "ready":
        setVoiceInfo(ev);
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
      case "turn_metrics":
        setEntries((es) => {
          const i = es.map((e) => e.speaker).lastIndexOf("agent");
          return i < 0 ? es : es.map((e, j) => (j === i ? { ...e, metrics: ev.metrics } : e));
        });
        break;
      case "call_ended":
        setEndReason(ev.reason);
        setPhase("ended");
        setBusy(false);
        setStreaming(undefined);
        setEntries((es) => [...es, { speaker: "event", text: `Call ended: ${label(ev.reason)}`, at: now() }]);
        ws.current?.close();
        break;
      case "error":
        setError(ev.message);
        setStreaming(undefined);
        setBusy(false);
        if (ev.fatal) {
          setPhase("ended");
          voice.current?.close();
        }
        break;
    }
  }

  async function start() {
    setError(null);
    setStarting(true);
    let vc: VoiceClient | null = null;
    try {
      if (mode === "voice") {
        // Create the audio context inside the click, then ask for the microphone before dialling.
        vc = new VoiceClient({
          onEvent,
          onStatus: setVoiceStatus,
          onLevel: (l) => {
            if (levelBar.current) levelBar.current.style.width = `${Math.min(100, Math.round(l * 400))}%`;
          },
        });
        try {
          await vc.openMic();
        } catch (e) {
          vc.close();
          throw new Error(
            `Microphone not available (${e instanceof Error ? e.message : String(e)}). ` +
              "Allow microphone access for this page in your browser, then try again.",
          );
        }
      }
      const res = await api.startCall(agentId, direction, contact, mode === "voice" ? "web_voice" : "text");
      setCallId(res.call_id);
      setModel(res.model);
      setState(res.state);
      setEndReason(null);
      setCallMode(mode);
      setVoiceInfo(null);
      setMuted(false);
      setEntries([
        { speaker: "event", text: `${direction === "outbound" ? "Outbound" : "Inbound"} call connected`, at: now() },
        { speaker: "agent", text: res.opening, at: now() },
      ]);
      if (vc) {
        vc.connect(callSocketUrl(res.call_id, "voice"));
        voice.current = vc;
      } else {
        const sock = new WebSocket(callSocketUrl(res.call_id));
        sock.onmessage = (m) => onEvent(JSON.parse(m.data));
        sock.onclose = () => setBusy(false);
        ws.current = sock;
        setTimeout(() => inputRef.current?.focus(), 0);
      }
      setPhase("live");
    } catch (e) {
      vc?.close();
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setStarting(false);
    }
  }

  function send(text: string) {
    const t = text.trim();
    if (!t || phase !== "live") return;
    if (callMode === "voice") {
      voice.current?.sendText(t); // the server echoes it back as caller_transcript
      setInput("");
      return;
    }
    if (busy || ws.current?.readyState !== WebSocket.OPEN) return;
    setEntries((es) => [...es, { speaker: "caller", text: t, at: now() }]);
    setInput("");
    setBusy(true);
    setStreaming("");
    setError(null);
    ws.current.send(JSON.stringify({ type: "caller_text", text: t }));
  }

  function hangup() {
    if (callMode === "voice") voice.current?.hangup();
    else ws.current?.send(JSON.stringify({ type: "hangup" }));
  }

  function toggleMute() {
    const m = !muted;
    setMuted(m);
    voice.current?.setMuted(m);
  }

  function reset() {
    ws.current?.close();
    voice.current?.close();
    voice.current = null;
    setPhase("setup");
    setEntries([]);
    setState(null);
    setCallId(null);
    setError(null);
    setStreaming(undefined);
  }

  if (loadError) return <div className="error-box">{loadError}</div>;
  if (!agents) return <p className="muted">Loading…</p>;
  if (agents.length === 0) return <p>No agents yet. <Link to="/agents">Create one</Link>.</p>;

  const speechMissing = mode === "voice" && speech && !speech.ready;

  return (
    <div>
      <div className="page-head">
        <h1>Test call</h1>
        <p className="muted">
          {mode === "voice"
            ? "Voice call in the browser: talk to the agent through your microphone. Use headphones so the agent doesn't hear itself."
            : `Text-mode call: you play the ${direction === "outbound" ? "person being called" : "caller"} by typing.`}
        </p>
      </div>

      {phase === "setup" ? (
        <div className="card narrow">
          <div className="segmented">
            <button className={mode === "voice" ? "active" : ""} onClick={() => setMode("voice")}>
              🎙 Voice
            </button>
            <button className={mode === "text" ? "active" : ""} onClick={() => setMode("text")}>
              💬 Text
            </button>
          </div>
          <label>
            Agent
            <select
              value={agentId}
              onChange={(e) => {
                const next = new URLSearchParams(params);
                next.set("agent", e.target.value);
                setParams(next);
              }}
            >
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
          {mode === "voice" && speech && (
            <p className="muted small">
              Speech profile <b>{speech.profile}</b>: {speech.defaults.stt} {speech.defaults.stt_model} →{" "}
              {speech.defaults.tts}. The first voice call downloads the models (about 200 MB), which can take a few
              minutes.
            </p>
          )}
          {speechMissing && (
            <div className="error-box">
              Speech engines are not installed on the backend. In <code>backend/</code> run{" "}
              <code>pip install -r requirements-voice.txt</code> (or <code>make setup</code>), then restart the backend.
            </div>
          )}
          {error && <div className="error-box">{error}</div>}
          <button className="primary big" onClick={start} disabled={!agentId || starting || !!speechMissing}>
            {starting ? "Starting…" : mode === "voice" ? "📞 Start voice call" : "📞 Start call"}
          </button>
        </div>
      ) : (
        <div className="call-layout">
          <div className="card call-main">
            <div className="row space call-bar">
              <div>
                <b>{agent?.profile.name}</b> <span className="muted">· {model}</span>
                {voiceInfo && (
                  <span className="muted small">
                    {" "}
                    · {voiceInfo.stt} · {voiceInfo.tts}
                  </span>
                )}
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
            {callMode === "voice" && phase === "live" && (
              <div className={`voice-bar ${voiceStatus}`}>
                <div className="orb" />
                <div className="voice-status">{STATUS_TEXT[voiceStatus]}</div>
                <div className="level" title="Microphone level">
                  <div ref={levelBar} />
                </div>
                <button onClick={toggleMute}>{muted ? "🔇 Unmute" : "🎙 Mute"}</button>
              </div>
            )}
            {voiceInfo?.notes.map((n) => (
              <div key={n} className="note-box">
                {n}
              </div>
            ))}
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
                    placeholder={
                      callMode === "voice" ? "Or type instead of speaking…" : busy ? "Agent is speaking…" : "Say something…"
                    }
                    disabled={callMode === "text" && busy}
                  />
                  <button className="primary" disabled={(callMode === "text" && busy) || !input.trim()}>
                    Send
                  </button>
                </form>
                <div className="chips">
                  {QUICK_REPLIES.map((q) => (
                    <button key={q} className="chip" onClick={() => send(q)} disabled={callMode === "text" && busy}>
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
            <h4>{callMode === "voice" ? "Reply delay (you stop → agent speaks)" : "Latency (first agent words)"}</h4>
            {latencies.length ? (
              <p>
                median {ms(latencies[Math.floor(latencies.length / 2)])} · max {ms(latencies[latencies.length - 1])}
              </p>
            ) : (
              <p className="muted">Measured per turn once you reply.</p>
            )}
            {callMode === "voice" && (
              <p className="muted small">
                Counted from when the agent decides you have finished (after a{" "}
                {agent?.profile.call_rules?.end_of_turn_silence_ms ?? 700} ms pause): speech-to-text + Claude + voice.
                The breakdown is under each reply.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
