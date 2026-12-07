import { Link } from "react-router-dom";
import { api } from "../api";
import { formatTime, useLoad } from "../hooks";

export default function Agents() {
  const { data: agents, error } = useLoad(api.agents);

  return (
    <div>
      <div className="page-head row space">
        <div>
          <h1>Agents</h1>
          <p className="muted">One agent per domain. Each one is a profile (persona, script, knowledge, rules) — no code.</p>
        </div>
        <Link className="button primary" to="/agents/new">
          + New agent
        </Link>
      </div>
      {error && <div className="error-box">{error}</div>}
      <div className="grid">
        {agents?.map((a) => (
          <div key={a.id} className="card agent-card">
            <div className="row space">
              <h3>{a.profile.name}</h3>
              <span className="pill">v{a.version}</span>
            </div>
            <p className="muted">{a.profile.domain}</p>
            <p>{a.profile.description}</p>
            <dl className="kv small">
              <div>
                <dt>Persona</dt>
                <dd>
                  {a.profile.persona.agent_name}, {a.profile.persona.company}
                </dd>
              </div>
              <div>
                <dt>Model</dt>
                <dd>
                  {a.profile.llm.model ?? "default"} · effort {a.profile.llm.effort}
                </dd>
              </div>
              <div>
                <dt>Stages</dt>
                <dd>{a.profile.stages.map((s) => s.id).join(" → ")}</dd>
              </div>
              <div>
                <dt>Updated</dt>
                <dd>{formatTime(a.updated_at)}</dd>
              </div>
            </dl>
            <div className="row">
              <Link className="button primary" to={`/test-call?agent=${a.id}`}>
                📞 Test call
              </Link>
              <Link className="button" to={`/simulator?agent=${a.id}`}>
                Simulate
              </Link>
              <Link className="button" to={`/agents/${a.id}`}>
                Edit
              </Link>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
