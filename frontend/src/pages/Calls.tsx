import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import { AnalysisCard } from "../components/Results";
import { StatePanel } from "../components/StatePanel";
import { EndReason, Transcript } from "../components/Transcript";
import { formatTime, label, ms, useLoad } from "../hooks";

export function CallsList() {
  const { data: calls, error } = useLoad(() => api.calls());
  return (
    <div>
      <div className="page-head">
        <h1>Calls</h1>
        <p className="muted">Every test call and simulation, with transcript, outcome and analysis.</p>
      </div>
      {error && <div className="error-box">{error}</div>}
      <div className="card">
        <table className="table">
          <thead>
            <tr>
              <th>Started</th>
              <th>Agent</th>
              <th>Type</th>
              <th>Contact</th>
              <th>Duration</th>
              <th>Ended</th>
              <th>Summary</th>
            </tr>
          </thead>
          <tbody>
            {calls?.map((c) => (
              <tr key={c.id}>
                <td>
                  <Link to={`/calls/${c.id}`}>{formatTime(c.started_at)}</Link>
                </td>
                <td>
                  {c.agent_name} <span className="muted">v{c.agent_version}</span>
                </td>
                <td>
                  {label(c.channel)} · {c.direction}
                </td>
                <td>{Object.values(c.contact ?? {}).slice(0, 2).join(", ") || "–"}</td>
                <td>{c.duration_s != null ? `${Math.round(c.duration_s)} s` : "–"}</td>
                <td>{c.status === "in_progress" ? <span className="pill">live</span> : <EndReason reason={c.state?.end_reason} />}</td>
                <td className="muted clamp">{c.analysis?.summary ?? ""}</td>
              </tr>
            ))}
            {calls?.length === 0 && (
              <tr>
                <td colSpan={7} className="muted">
                  No calls yet. <Link to="/test-call">Make a test call</Link>.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function CallDetail() {
  const { id } = useParams();
  const { data: call, error, setData, reload } = useLoad(() => api.call(id!), [id]);
  const agent = useLoad(() => (call ? api.agent(call.agent_id) : Promise.resolve(null)), [call?.agent_id]);
  const [busy, setBusy] = useState(false);

  if (error) return <div className="error-box">{error}</div>;
  if (!call) return <p className="muted">Loading…</p>;

  const latencies = call.transcript
    .map((t) => t.metrics?.first_text_ms)
    .filter((v): v is number => v != null)
    .sort((a, b) => a - b);

  async function reanalyze() {
    setBusy(true);
    try {
      setData(await api.reanalyze(call!.id));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="page-head">
        <Link to="/calls">← Calls</Link>
        <h1>
          {call.agent_name} <span className="muted">v{call.agent_version}</span>
        </h1>
        <p className="muted">
          {formatTime(call.started_at)} · {label(call.channel)} · {call.direction} · {call.model}
          {call.duration_s != null && ` · ${Math.round(call.duration_s)} s`}
          {latencies.length > 0 && ` · first words median ${ms(latencies[Math.floor(latencies.length / 2)])}`}
        </p>
      </div>
      <div className="call-layout">
        <div className="card call-main">
          <Transcript entries={call.transcript} />
        </div>
        <div>
          {call.analysis ? (
            <AnalysisCard analysis={call.analysis}>
              <button onClick={reanalyze} disabled={busy}>
                {busy ? "Analysing…" : "Re-run analysis"}
              </button>
            </AnalysisCard>
          ) : (
            <div className="card">
              <h3>Post-call analysis</h3>
              {call.analysis_error ? (
                <div className="error-box">{call.analysis_error}</div>
              ) : call.status === "completed" && call.channel !== "simulation" ? (
                <p className="muted">
                  Running… <button className="link" onClick={() => void reload()}>refresh</button>
                </p>
              ) : (
                <p className="muted">Not analysed.</p>
              )}
              {call.status === "completed" && (
                <button onClick={reanalyze} disabled={busy}>
                  {busy ? "Analysing…" : "Run analysis"}
                </button>
              )}
            </div>
          )}
          {call.state && agent.data && (
            <div className="card">
              <StatePanel
                state={call.state}
                stages={agent.data.profile.stages}
                maxDeflections={agent.data.profile.guardrails?.max_deflections}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
