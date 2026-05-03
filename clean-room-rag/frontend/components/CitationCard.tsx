import { ContextChunk } from "@/lib/types";

interface Props {
  chunk: ContextChunk;
  index: number;
}

export default function CitationCard({ chunk, index }: Props) {
  const title = chunk.source_title?.trim() || "Untitled source";
  const hasUrl = Boolean(chunk.source_url && chunk.source_url.trim().length > 0);
  const score = chunk.relevance_score != null ? chunk.relevance_score.toFixed(3) : null;

  return (
    <div className="citation-card">
      <span className="citation-index">[{index}]</span>
      <div className="citation-body">
        <div className="citation-title">
          {hasUrl ? (
            <a href={chunk.source_url} target="_blank" rel="noreferrer">
              {title}
            </a>
          ) : (
            <span>{title}</span>
          )}
        </div>
        <div className="citation-authors">{chunk.authors}</div>
        <div className="citation-meta">
          {chunk.page_number != null && (
            <span className="citation-page">Page {chunk.page_number}</span>
          )}
          {score && <span className="citation-score">Score {score}</span>}
        </div>
      </div>
    </div>
  );
}
