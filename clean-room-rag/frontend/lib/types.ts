export type GroundingLevel = "grounded" | "weak" | "not_found";
export type AppMode = "open" | "private";
export type MessageRole = "user" | "assistant" | "error";

export interface ContextChunk {
  text: string;
  source_title: string;
  source_url: string;
  authors: string;
  relevance_score: number | null;
  page_number: number | null;
}

export interface RAGResponse {
  answer: string;
  chunks: ContextChunk[];
  mode: AppMode;
  grounding: GroundingLevel;
  latency_ms: number;
  provider: string;
}

export interface Message {
  id: string;
  role: MessageRole;
  content: string;
  chunks?: ContextChunk[];
  grounding?: GroundingLevel;
  latency_ms?: number;
  provider?: string;
  timestamp: number;
}

export interface HealthStatus {
  ok: boolean;
  ollama: string;
  model: string;
  model_available: boolean;
}

export interface BackendError {
  code: string;
  message: string;
  retryable: boolean;
}
