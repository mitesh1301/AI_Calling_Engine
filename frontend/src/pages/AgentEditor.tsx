import { useEffect, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api } from "../api";
import { formatTime, useLoad } from "../hooks";

/**
 * YAML editor for an agent profile. A form-based builder comes in milestone M3; YAML keeps every
 * option available from day one, and the same files live in domains/.
 */
export default function AgentEditor() {
  const { id } = useParams();
  const isNew = !id;
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const [text, setText] = useState("");
  const [original, setOriginal] = useState("");
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const [prompt, setPrompt] = useState<string | null>(null);
  const agents = useLoad(api.agents);
  const versions = useLoad(() => (id ? api.agentVersions(id) : Promise.resolve([])), [id]);

  // Load the agent, or for a new agent, copy an existing one as a starting point.
  const source = id ?? params.get("from") ?? agents.data?.[0]?.id;
  useEffect(() => {
    if (!source) return;
    api
      .agentYaml(source)
      .then(({ yaml }) => {
        const start = isNew
          ? yaml.replace(/^id: .*$/m, "id: my-new-agent").replace(/^name: .*$/m, "name: My new agent")
          : yaml;
        setText(start);
        setOriginal(isNew ? "" : start);
      })
      .catch((e) => setMessage({ kind: "error", text: String(e.message ?? e) }));
  }, [source, isNew]);

  async function validate() {
    try {
      await api.validateAgent(text);
      setMessage({ kind: "ok", text: "Valid ✓" });
    } catch (e) {
      setMessage({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    }
  }

  async function save() {
    try {
      const saved = isNew ? await api.createAgent(text) : await api.updateAgent(id!, text);
      setMessage({ kind: "ok", text: `Saved as version ${saved.version}` });
      setOriginal(text);
      if (isNew) navigate(`/agents/${saved.id}`);
      else void versions.reload();
    } catch (e) {
      setMessage({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    }
  }

  async function remove() {
    if (!id || !confirm(`Delete agent "${id}"? Its past calls stay in the call log.`)) return;
    await api.deleteAgent(id);
    navigate("/agents");
  }

  async function showPrompt() {
    if (!id) return;
    setPrompt(prompt ? null : (await api.agentPrompt(id)).system_prompt);
  }

  const dirty = text !== original;

  return (
    <div>
      <div className="page-head row space">
        <div>
          <Link to="/agents">← Agents</Link>
          <h1>{isNew ? "New agent" : `Edit ${id}`}</h1>
          <p className="muted">
            Agent profile in YAML. Placeholders like <code>{"{{contact.first_name|there}}"}</code> fill in per call.
            Saving creates a new version; past calls keep the version they ran with.
          </p>
        </div>
        <div className="row">
          {isNew && agents.data && (
            <select value={source ?? ""} onChange={(e) => navigate(`/agents/new?from=${e.target.value}`)}>
              {agents.data.map((a) => (
                <option key={a.id} value={a.id}>
                  Start from: {a.profile.name}
                </option>
              ))}
            </select>
          )}
          <button onClick={validate}>Validate</button>
          <button className="primary" onClick={save} disabled={!dirty && !isNew}>
            {isNew ? "Create agent" : "Save new version"}
          </button>
        </div>
      </div>
      {message && <div className={message.kind === "ok" ? "ok-box" : "error-box"}>{message.text}</div>}
      <div className="editor-layout">
        <textarea className="yaml" spellCheck={false} value={text} onChange={(e) => setText(e.target.value)} />
        {!isNew && (
          <div className="card">
            <h4>Versions</h4>
            <ul className="plain">
              {versions.data?.map((v) => (
                <li key={v.version}>
                  v{v.version} <span className="muted">· {formatTime(v.created_at)} · {v.note}</span>
                </li>
              ))}
            </ul>
            <div className="column">
              <Link className="button" to={`/test-call?agent=${id}`}>
                📞 Test call
              </Link>
              <button onClick={showPrompt}>{prompt ? "Hide" : "Show"} compiled prompt</button>
              <button className="danger" onClick={remove}>
                Delete agent
              </button>
            </div>
          </div>
        )}
      </div>
      {prompt && (
        <div className="card">
          <h3>System prompt sent to Claude</h3>
          <pre className="prompt">{prompt}</pre>
        </div>
      )}
    </div>
  );
}
