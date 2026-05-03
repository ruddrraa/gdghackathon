import { Message } from "@/lib/types";
import CitationCard from "./CitationCard";

const GROUNDING_CONFIG = {
  grounded: { label: "Grounded", cls: "grounding-grounded" },
  weak: { label: "Weak sources", cls: "grounding-weak" },
  not_found: { label: "Not found", cls: "grounding-notfound" },
};

export default function MessageBubble({ message }: { message: Message }) {
  const grounding = message.grounding ? GROUNDING_CONFIG[message.grounding] : null;
  const hasCitations = Boolean(message.chunks && message.chunks.length > 0);
  const showNoCitations = message.role === "assistant" && !hasCitations;

  return (
    <div className={`message-bubble ${message.role}`}>
      {grounding && (
        <div className="bubble-meta">
          <span className={`grounding-badge ${grounding.cls}`}>{grounding.label}</span>
          {message.latency_ms != null && (
            <span className="bubble-latency">{message.latency_ms} ms</span>
          )}
          {message.provider && <span className="bubble-provider">{message.provider}</span>}
        </div>
      )}
      <div className="bubble-content">{message.content}</div>
      {hasCitations && (
        <div className="citation-list" aria-label="Sources">
          {message.chunks?.map((chunk, i) => (
            <CitationCard key={`${chunk.source_title}-${i}`} chunk={chunk} index={i + 1} />
          ))}
        </div>
      )}
      {showNoCitations && <div className="citation-empty">No sources available.</div>}
    </div>
  );
}
