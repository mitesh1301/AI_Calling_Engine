import { useEffect, useRef } from "react";
import { label, ms } from "../hooks";
import type { TranscriptEntry } from "../types";

interface Props {
  entries: TranscriptEntry[];
  /** Agent text still streaming in (live calls). */
  streaming?: string;
  showTools?: boolean;
  autoScroll?: boolean;
}

export function Transcript({ entries, streaming, showTools = true, autoScroll = false }: Props) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (autoScroll) end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [entries.length, streaming, autoScroll]);

  return (
    <div className="transcript">
      {entries.map((e, i) => {
        if (e.speaker === "tool") {
          if (!showTools) return null;
          return (
            <div key={i} className={`tool-line ${e.data?.is_error ? "error" : ""}`}>
              <span className="tool-name">⚙ {e.tool}</span>
              <code>{JSON.stringify(e.data?.input ?? {})}</code>
              <span className="muted">→ {e.text}</span>
            </div>
          );
        }
        if (e.speaker === "event") {
          return (
            <div key={i} className="event-line">
              {e.text}
            </div>
          );
        }
        return (
          <div key={i} className={`bubble ${e.speaker}`}>
            <div className="who">{e.speaker === "agent" ? "Agent" : "Caller"}</div>
            <div>{e.text}</div>
            {e.metrics && e.metrics.voice_latency_ms != null && (
              <div
                className="metrics"
                title="From the moment the caller stopped speaking until the agent's voice started"
              >
                replied in {ms(e.metrics.voice_latency_ms)} · speech-to-text {ms(e.metrics.stt_ms)} · Claude first
                words {ms(e.metrics.first_text_ms)} · voice {ms(e.metrics.tts_first_audio_ms)}
              </div>
            )}
            {e.metrics && e.metrics.voice_latency_ms == null && (
              <div className="metrics" title="Time from the caller's message to the agent's first words">
                first words {ms(e.metrics.first_text_ms)} · {e.metrics.llm_calls} LLM call
                {e.metrics.llm_calls === 1 ? "" : "s"}
                {e.metrics.cache_read_tokens > 0 && ` · ${e.metrics.cache_read_tokens} cached tokens`}
              </div>
            )}
          </div>
        );
      })}
      {streaming !== undefined && (
        <div className="bubble agent streaming">
          <div className="who">Agent</div>
          <div>{streaming || <span className="typing">…</span>}</div>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}

export function EndReason({ reason }: { reason: string | null | undefined }) {
  if (!reason) return <span className="pill">in progress</span>;
  const good = ["goal_achieved", "callback_scheduled", "details_sent"].includes(reason);
  const bad = ["error", "do_not_call", "not_interested"].includes(reason);
  return <span className={`pill ${good ? "good" : bad ? "bad" : ""}`}>{label(reason)}</span>;
}
