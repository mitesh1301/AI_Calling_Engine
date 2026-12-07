import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api";
import { JudgeCard } from "../components/Results";
import { EndReason, Transcript } from "../components/Transcript";
import { formatTime, useLoad } from "../hooks";
import type { SimulationRun } from "../types";

export default function Simulator() {
  const [params, setParams] = useSearchParams();
  const agents = useLoad(api.agents);
  const personas = useLoad(api.personas);
  const agentId = params.get("agent") ?? agents.data?.[0]?.id ?? "";
  const runId = params.get("run");
  const runs = useLoad(() => api.simulations(agentId || undefined), [agentId]);
  const [personaId, setPersonaId] = useState("skeptical_tester");
  const [turns, setTurns] = useState(14);
  const [run, setRun] = useState<SimulationRun | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Poll the selected run while it's running.
  useEffect(() => {
    if (!runId) return setRun(null);
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const r = await api.simulation(runId);
        if (stop) return;
        setRun(r);
        if (r.status === "running") timer = setTimeout(tick, 1500);
        else void runs.reload();
      } catch (e) {
        setError(String(e));
      }
    };
    void tick();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [runId]); // eslint-disable-line react-hooks/exhaustive-deps

  async function start() {
    setError(null);
    try {
      const { id } = await api.startSimulation(agentId, personaId, turns);
      setParams({ agent: agentId, run: id });
      void runs.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  const persona = personas.data?.personas.find((p) => p.id === personaId);

  return (
    <div>
      <div className="page-head">
        <h1>Simulator</h1>
        <p className="muted">
          Claude plays a caller persona against your agent, then a judge scores the call. Use it after every
          profile change. Each run makes several Claude calls.
        </p>
      </div>
      <div className="sim-layout">
        <div className="card">
          <label>
            Agent
            <select value={agentId} onChange={(e) => setParams({ agent: e.target.value })}>
              {agents.data?.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.profile.name} (v{a.version})
                </option>
              ))}
            </select>
          </label>
          <label>
            Caller persona
            <select value={personaId} onChange={(e) => setPersonaId(e.target.value)}>
              {personas.data?.personas.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          {persona && (
            <p className="muted small">
              {persona.description} {persona.behavior}
            </p>
          )}
          <label>
            Max caller turns
            <input type="number" min={2} max={40} value={turns} onChange={(e) => setTurns(Number(e.target.value))} />
          </label>
          {error && <div className="error-box">{error}</div>}
          <button className="primary big" onClick={start} disabled={!agentId}>
            ▶ Run simulation
          </button>

          <h4>Past runs</h4>
          <ul className="plain runs">
            {runs.data?.map((r) => (
              <li key={r.id} className={r.id === runId ? "selected" : ""}>
                <button className="link" onClick={() => setParams({ agent: agentId, run: r.id })}>
                  {r.persona_name}
                </button>
                <span className="muted"> v{r.agent_version} · {formatTime(r.created_at)} </span>
                {r.status === "running" ? (
                  <span className="pill">running</span>
                ) : r.status === "failed" ? (
                  <span className="pill bad">error</span>
                ) : (
                  <span className={`pill ${r.passed ? "good" : "bad"}`}>
                    {r.passed ? "pass" : "fail"} {r.judge ? `${r.judge.overall}/5` : ""}
                  </span>
                )}
              </li>
            ))}
            {runs.data?.length === 0 && <li className="muted">No runs yet</li>}
          </ul>
        </div>

        <div>
          {!run ? (
            <div className="card muted">Pick a persona and run a simulation, or open a past run.</div>
          ) : (
            <>
              <div className="card">
                <div className="row space">
                  <h3>
                    {run.agent_name} vs {run.persona_name}
                  </h3>
                  <div className="row">
                    {run.status === "running" && <span className="pill">running…</span>}
                    {run.state?.ended && <EndReason reason={run.state.end_reason} />}
                    {run.call_id && <Link to={`/calls/${run.call_id}`}>Call record →</Link>}
                  </div>
                </div>
                {run.error && <div className="error-box">{run.error}</div>}
                <Transcript entries={run.transcript ?? []} />
              </div>
              {run.judge && <JudgeCard judge={run.judge} passed={run.passed} />}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
