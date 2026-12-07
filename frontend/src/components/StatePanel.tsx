import { label } from "../hooks";
import type { CallState, Stage } from "../types";
import { EndReason } from "./Transcript";

export function StatePanel({ state, stages, maxDeflections }: { state: CallState; stages: Stage[]; maxDeflections?: number }) {
  const current = stages.findIndex((s) => s.id === state.stage);
  return (
    <div className="state-panel">
      <h4>Stage</h4>
      <ol className="stages">
        {stages.map((s, i) => (
          <li key={s.id} className={i < current ? "done" : i === current ? "current" : ""} title={s.goal}>
            {label(s.id)}
          </li>
        ))}
      </ol>

      <h4>Collected details</h4>
      {Object.keys(state.fields).length === 0 ? (
        <p className="muted">None yet</p>
      ) : (
        <dl className="kv">
          {Object.entries(state.fields).map(([k, v]) => (
            <div key={k}>
              <dt>{label(k)}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      )}

      {state.caller_preferences.length > 0 && (
        <>
          <h4>Caller preferences</h4>
          <ul className="plain">
            {state.caller_preferences.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </>
      )}

      <h4>Counters</h4>
      <dl className="kv">
        <div>
          <dt>Off-topic deflections</dt>
          <dd>
            {state.deflections}
            {maxDeflections ? ` / ${maxDeflections}` : ""}
          </dd>
        </div>
        <div>
          <dt>Caller turns</dt>
          <dd>{state.caller_turns}</dd>
        </div>
      </dl>

      {(state.callback || state.details_sent.length > 0 || state.transfer || state.do_not_call) && (
        <>
          <h4>Actions</h4>
          <ul className="plain">
            {state.callback && <li>📅 Callback: {state.callback.time_window}</li>}
            {state.details_sent.map((d, i) => (
              <li key={i}>
                ✉ Details via {d.channel}
                {d.destination ? ` to ${d.destination}` : ""}
              </li>
            ))}
            {state.transfer && <li>↪ Transferred: {state.transfer.reason}</li>}
            {state.do_not_call && <li>⛔ Added to do-not-call</li>}
          </ul>
        </>
      )}

      {state.ended && (
        <>
          <h4>Ended</h4>
          <EndReason reason={state.end_reason} />
          {state.end_summary && <p className="muted">{state.end_summary}</p>}
        </>
      )}
    </div>
  );
}
