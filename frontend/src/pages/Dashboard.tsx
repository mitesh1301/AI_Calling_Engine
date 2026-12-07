import { Link } from "react-router-dom";
import { api } from "../api";
import { label, useLoad } from "../hooks";

export default function Dashboard() {
  const health = useLoad(api.health);
  const stats = useLoad(api.stats);
  const h = health.data;
  const s = stats.data;

  return (
    <div>
      <div className="page-head">
        <h1>Dashboard</h1>
      </div>

      {health.error && (
        <div className="error-box">
          Can't reach the backend ({health.error}). Is it running? Start everything with <code>make dev</code>.
        </div>
      )}

      {h && (
        <div className="grid">
          <div className="card">
            <h4>Database</h4>
            <p>
              <span className={`dot ${h.db.ok ? "ok" : "bad"}`} /> MongoDB {h.db.ok ? "connected" : "not reachable"} ·{" "}
              {h.db.name}
            </p>
            {h.db.error && <p className="muted small">{h.db.error}</p>}
          </div>
          <div className="card">
            <h4>Claude</h4>
            <p>
              <span className={`dot ${h.llm.credentials_configured === false ? "bad" : "ok"}`} />
              {h.llm.provider === "anthropic" ? "Anthropic API" : "Amazon Bedrock"} · {h.llm.default_model}
            </p>
            {h.llm.credentials_configured === false && (
              <p className="muted small">
                No API key found. Set <code>ANTHROPIC_API_KEY</code> in <code>.env</code> and restart the backend.
              </p>
            )}
          </div>
        </div>
      )}

      {s && (
        <div className="grid stats">
          <Stat value={s.agents} label="Agents" to="/agents" />
          <Stat value={s.calls} label="Calls" to="/calls" />
          <Stat value={s.goal_achieved} label="Goal achieved (analysed)" />
          <Stat
            value={s.simulations ? `${s.simulations_passed}/${s.simulations}` : 0}
            label="Simulations passed"
            to="/simulator"
          />
        </div>
      )}

      {s && Object.keys(s.end_reasons).length > 0 && (
        <div className="card">
          <h4>How calls ended</h4>
          <ul className="bars">
            {Object.entries(s.end_reasons).map(([reason, n]) => (
              <li key={reason}>
                <span>{label(reason === "None" ? "in progress" : reason)}</span>
                <span className="bar" style={{ width: `${(100 * n) / Math.max(s.calls, 1)}%` }} />
                <b>{n}</b>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="card">
        <h4>Get started</h4>
        <ol>
          <li>
            Open <Link to="/agents">Agents</Link> and pick the demo agent (payments partnership) or the clinic agent.
          </li>
          <li>
            Make a <Link to="/test-call">test call</Link>: you play the person being called.
          </li>
          <li>
            Run the <Link to="/simulator">simulator</Link> with the "skeptical tester" persona from the reference
            demo.
          </li>
          <li>Edit the agent's YAML to make it your own domain, save, and test again.</li>
        </ol>
      </div>
    </div>
  );
}

function Stat({ value, label: text, to }: { value: number | string; label: string; to?: string }) {
  const body = (
    <>
      <div className="stat-value">{value}</div>
      <div className="muted">{text}</div>
    </>
  );
  return <div className="card stat">{to ? <Link to={to}>{body}</Link> : body}</div>;
}
