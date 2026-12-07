import type { ReactNode } from "react";
import { label } from "../hooks";
import type { CallAnalysis, JudgeResult } from "../types";

function Score({ value }: { value: number }) {
  return <span className={`score s${value}`}>{value}/5</span>;
}

export function JudgeCard({ judge, passed }: { judge: JudgeResult; passed: boolean | null | undefined }) {
  return (
    <div className="card">
      <div className="row space">
        <h3>Judge</h3>
        <span className={`pill ${passed ? "good" : "bad"}`}>{passed ? "PASS" : "FAIL"}</span>
      </div>
      <p>
        Overall <Score value={judge.overall} /> · goal reached: <b>{judge.goal_reached ? "yes" : "no"}</b>
      </p>
      <p>{judge.summary}</p>
      <table className="table compact">
        <tbody>
          {judge.scores.map((s) => (
            <tr key={s.criterion}>
              <td>{label(s.criterion)}</td>
              <td>
                <Score value={s.score} />
              </td>
              <td className="muted">{s.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {judge.violations.length > 0 && (
        <>
          <h4>Violations</h4>
          <ul>
            {judge.violations.map((v, i) => (
              <li key={i}>{v}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

export function AnalysisCard({ analysis, children }: { analysis: CallAnalysis; children?: ReactNode }) {
  return (
    <div className="card">
      <h3>Post-call analysis</h3>
      <p>{analysis.summary}</p>
      <dl className="kv">
        <div>
          <dt>Outcome</dt>
          <dd>{label(analysis.outcome)}</dd>
        </div>
        <div>
          <dt>Goal achieved</dt>
          <dd>{analysis.goal_achieved ? "yes" : "no"}</dd>
        </div>
        <div>
          <dt>Sentiment</dt>
          <dd>{analysis.caller_sentiment}</dd>
        </div>
        <div>
          <dt>Next step</dt>
          <dd>{analysis.next_step ?? "–"}</dd>
        </div>
        {Object.entries(analysis.fields ?? {}).map(([k, v]) => (
          <div key={k}>
            <dt>{label(k)}</dt>
            <dd>{v == null ? "–" : Array.isArray(v) ? v.join(", ") || "–" : String(v)}</dd>
          </div>
        ))}
      </dl>
      {analysis.objections?.length > 0 && (
        <>
          <h4>Objections</h4>
          <ul>
            {analysis.objections.map((o, i) => (
              <li key={i}>{o}</li>
            ))}
          </ul>
        </>
      )}
      {analysis.agent_issues?.length > 0 && (
        <>
          <h4>Agent issues</h4>
          <ul>
            {analysis.agent_issues.map((o, i) => (
              <li key={i}>{o}</li>
            ))}
          </ul>
        </>
      )}
      {children}
    </div>
  );
}
