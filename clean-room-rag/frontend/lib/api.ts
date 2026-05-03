import { RAGResponse, HealthStatus } from "./types";

const BACKEND = "http://localhost:8000";

type ErrorDetail = { code?: string; message?: string; retryable?: boolean };

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function toErrorDetail(payload: unknown): ErrorDetail {
  if (!isObject(payload)) return {};
  const code = typeof payload.code === "string" ? payload.code : undefined;
  const message = typeof payload.message === "string" ? payload.message : undefined;
  const retryable = typeof payload.retryable === "boolean" ? payload.retryable : undefined;
  return { code, message, retryable };
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const raw = (await res.json().catch(() => ({}))) as unknown;
    const detail = isObject(raw) && "detail" in raw ? (raw as Record<string, unknown>).detail : raw;
    const parsed = toErrorDetail(detail);
    throw {
      code: parsed.code ?? "UNKNOWN_ERROR",
      message: parsed.message ?? `Request failed with status ${res.status}`,
      retryable: parsed.retryable ?? false,
    };
  }
  return res.json() as Promise<T>;
}

export async function queryOpenAccess(
  query: string,
  requestId: string,
  topK = 3
): Promise<RAGResponse> {
  const res = await fetch(`${BACKEND}/query/open`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Request-ID": requestId,
    },
    body: JSON.stringify({ query, top_k: topK, request_id: requestId }),
    signal: AbortSignal.timeout(120_000),
  });
  return handleResponse<RAGResponse>(res);
}

export async function ingestDocument(
  file: File,
  sessionId: string,
  requestId: string
): Promise<{ session_id: string; chunks_indexed: number; filename: string }> {
  const form = new FormData();
  form.append("file", file);
  form.append("session_id", sessionId);

  const res = await fetch(`${BACKEND}/private/ingest`, {
    method: "POST",
    headers: { "X-Request-ID": requestId },
    body: form,
    signal: AbortSignal.timeout(60_000),
  });
  return handleResponse(res);
}

export async function queryPrivate(
  query: string,
  sessionId: string,
  requestId: string,
  topK = 10
): Promise<RAGResponse> {
  const res = await fetch(`${BACKEND}/private/query`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Request-ID": requestId,
    },
    body: JSON.stringify({ query, session_id: sessionId, top_k: topK, request_id: requestId }),
    signal: AbortSignal.timeout(120_000),
  });
  return handleResponse<RAGResponse>(res);
}

export async function fetchHealth(): Promise<HealthStatus> {
  try {
    const res = await fetch(`${BACKEND}/health`, {
      signal: AbortSignal.timeout(6000),
    });
    return res.json();
  } catch {
    return { ok: false, ollama: "unreachable", model: "llama3", model_available: false };
  }
}

export async function deleteSession(sessionId: string): Promise<void> {
  await fetch(`${BACKEND}/private/session/${sessionId}`, { method: "DELETE" });
}
