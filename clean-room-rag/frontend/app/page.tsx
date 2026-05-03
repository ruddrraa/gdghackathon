"use client";
import { useEffect, useCallback, useReducer } from "react";
import { Message, HealthStatus, BackendError, AppMode } from "@/lib/types";
import { queryOpenAccess, queryPrivate, ingestDocument, fetchHealth, deleteSession } from "@/lib/api";
import ChatWindow from "@/components/ChatWindow";
import FileUploader from "@/components/FileUploader";
import StatusBar from "@/components/StatusBar";

type AppStatus = "idle" | "loading" | "ingesting" | "error" | "ready";

interface AppState {
  mode: AppMode;
  messages: Message[];
  query: string;
  status: AppStatus;
  statusMsg: string;
  sessionId: string;
  documentReady: boolean;
  chunksIndexed: number | null;
  health: HealthStatus | null;
}

type Action =
  | { type: "SET_MODE"; mode: AppMode }
  | { type: "ADD_MESSAGE"; message: Message }
  | { type: "SET_QUERY"; query: string }
  | { type: "SET_STATUS"; status: AppStatus; msg?: string }
  | { type: "SET_DOCUMENT_READY"; chunks: number; sessionId: string }
  | { type: "SET_HEALTH"; health: HealthStatus }
  | { type: "RESET" };

function generateId(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "SET_MODE":
      return {
        ...state,
        mode: action.mode,
        messages: [],
        query: "",
        status: "idle",
        statusMsg: "",
        sessionId: generateId(),
        documentReady: false,
        chunksIndexed: null,
      };
    case "ADD_MESSAGE":
      return { ...state, messages: [...state.messages, action.message] };
    case "SET_QUERY":
      return { ...state, query: action.query };
    case "SET_STATUS":
      return { ...state, status: action.status, statusMsg: action.msg ?? "" };
    case "SET_DOCUMENT_READY":
      return { ...state, documentReady: true, chunksIndexed: action.chunks, sessionId: action.sessionId };
    case "SET_HEALTH":
      return { ...state, health: action.health };
    case "RESET":
      return {
        ...state,
        messages: [],
        query: "",
        status: "idle",
        statusMsg: "",
        sessionId: generateId(),
        documentReady: false,
        chunksIndexed: null,
      };
    default:
      return state;
  }
}

const INITIAL_STATE: AppState = {
  mode: "open",
  messages: [],
  query: "",
  status: "idle",
  statusMsg: "",
  sessionId: generateId(),
  documentReady: false,
  chunksIndexed: null,
  health: null,
};

const ERROR_MESSAGES: Record<string, string> = {
  ARXIV_NO_RESULTS: "No papers found. Try different keywords.",
  ARXIV_TIMEOUT: "arXiv timed out. Please retry.",
  OLLAMA_UNREACHABLE: "Ollama is not running. Start it with: ollama serve",
  OLLAMA_MODEL_NOT_FOUND: "Llama 3 not found. Run: ollama pull llama3",
  LLM_TIMEOUT: "Model timed out. Please retry.",
  SESSION_NOT_FOUND: "Session expired. Please re-upload your document.",
  FILE_TOO_LARGE: "File exceeds 20MB limit.",
  FILE_TYPE_UNSUPPORTED: "Only PDF, DOCX, TXT, MD/MARKDOWN, and TEX files are supported.",
  INGESTION_NO_TEXT: "No readable text found. Try a different document.",
  INGESTION_PARSE_ERROR: "Could not parse the file. It may be corrupted.",
  BACKEND_UNREACHABLE: "Backend is unreachable. Is it running on port 8000?",
  UNKNOWN_ERROR: "An unexpected error occurred. Please retry.",
};

function getErrorMessage(err: unknown): string {
  if (!err || typeof err !== "object") return ERROR_MESSAGES.UNKNOWN_ERROR;
  const e = err as BackendError;
  return ERROR_MESSAGES[e?.code] ?? e?.message ?? ERROR_MESSAGES.UNKNOWN_ERROR;
}

export default function Home() {
  const [state, dispatch] = useReducer(reducer, INITIAL_STATE);

  useEffect(() => {
    fetchHealth().then((h) => dispatch({ type: "SET_HEALTH", health: h }));
    const id = setInterval(
      () => fetchHealth().then((h) => dispatch({ type: "SET_HEALTH", health: h })),
      30_000
    );
    return () => clearInterval(id);
  }, []);

  const addMessage = useCallback((msg: Omit<Message, "id" | "timestamp">) => {
    dispatch({
      type: "ADD_MESSAGE",
      message: { ...msg, id: generateId(), timestamp: Date.now() },
    });
  }, []);

  const handleModeChange = (mode: AppMode) => {
    if (state.mode === mode) return;
    dispatch({ type: "SET_MODE", mode });
  };

  const handleUpload = async (file: File) => {
    dispatch({ type: "SET_STATUS", status: "ingesting", msg: `Indexing ${file.name}...` });
    try {
      const requestId = generateId();
      const result = await ingestDocument(file, state.sessionId, requestId);
      dispatch({
        type: "SET_DOCUMENT_READY",
        chunks: result.chunks_indexed,
        sessionId: result.session_id,
      });
      dispatch({
        type: "SET_STATUS",
        status: "ready",
        msg: `Indexed ${result.chunks_indexed} chunks from ${result.filename}`,
      });
    } catch (err) {
      dispatch({ type: "SET_STATUS", status: "error", msg: getErrorMessage(err) });
    }
  };

  const handleSubmit = async () => {
    const trimmed = state.query.trim();
    if (!trimmed) return;
    if (state.status === "loading" || state.status === "ingesting") return;
    if (state.mode === "private" && !state.documentReady) {
      dispatch({ type: "SET_STATUS", status: "error", msg: "Upload a document first." });
      return;
    }
    if (trimmed.length > 500) {
      dispatch({ type: "SET_STATUS", status: "error", msg: "Query too long (max 500 characters)." });
      return;
    }

    addMessage({ role: "user", content: trimmed });
    dispatch({ type: "SET_QUERY", query: "" });
    dispatch({ type: "SET_STATUS", status: "loading", msg: "Retrieving sources and generating answer..." });

    const requestId = generateId();
    try {
      const response =
        state.mode === "open"
          ? await queryOpenAccess(trimmed, requestId)
          : await queryPrivate(trimmed, state.sessionId, requestId);

      addMessage({
        role: "assistant",
        content: response.answer,
        chunks: response.chunks,
        grounding: response.grounding,
        latency_ms: response.latency_ms,
        provider: response.provider,
      });
      dispatch({ type: "SET_STATUS", status: "idle" });
    } catch (err) {
      const msg = getErrorMessage(err);
      addMessage({ role: "error", content: msg });
      dispatch({ type: "SET_STATUS", status: "error", msg });
    }
  };

  const handleReset = async () => {
    await deleteSession(state.sessionId).catch(() => {});
    dispatch({ type: "RESET" });
  };

  const healthLabel = (() => {
    if (!state.health) return "Checking";
    if (!state.health.ok) return state.health.ollama === "unreachable" ? "Ollama offline" : "Degraded";
    return `OK: ${state.health.model}`;
  })();

  const healthCls = !state.health
    ? "health-checking"
    : state.health.ok
    ? "health-ok"
    : "health-error";

  const isBusy = state.status === "loading" || state.status === "ingesting";
  const canSend = Boolean(state.query.trim()) && !isBusy && (state.mode === "open" || state.documentReady);
  const placeholder =
    state.mode === "open"
      ? "Ask a research question grounded in arXiv sources"
      : state.documentReady
      ? "Ask a question about your document"
      : "Upload a document to start";

  return (
    <main className="app-shell">
      <header className="app-header">
        <div className="brand">
          <div className="brand-mark">CR</div>
          <div>
            <div className="app-title">Clean Room RAG</div>
            <div className="app-subtitle">Ask research questions. Get verified answers.</div>
          </div>
        </div>
        <div className={`health-badge ${healthCls}`}>{healthLabel}</div>
      </header>

      <section className="mode-panel">
        <div className="mode-head">
          <div className="mode-title">Choose your research mode</div>
          <div className="mode-subtitle">Select how you want to get answers</div>
        </div>
        <div className="mode-grid">
          <button
            className={`mode-card left ${state.mode === "open" ? "active" : ""}`}
            onClick={() => handleModeChange("open")}
            aria-pressed={state.mode === "open"}
          >
            <div className="mode-icon">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <circle cx="12" cy="12" r="9" />
                <path d="M3.5 12h17" />
                <path d="M12 3c2.4 2.7 2.4 14.3 0 18" />
                <path d="M12 3c-2.4 2.7-2.4 14.3 0 18" />
              </svg>
            </div>
            <div className="mode-name">Open Access</div>
            <div className="mode-desc">Search arXiv papers</div>
          </button>
          <button
            className={`mode-card right ${state.mode === "private" ? "active" : ""}`}
            onClick={() => handleModeChange("private")}
            aria-pressed={state.mode === "private"}
          >
            <div className="mode-icon">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <rect x="5" y="10" width="14" height="10" rx="2" />
                <path d="M8 10V8a4 4 0 0 1 8 0v2" />
              </svg>
            </div>
            <div className="mode-name">Private Mode</div>
            <div className="mode-desc">Ask your uploaded document</div>
          </button>
        </div>
      </section>

      {state.mode === "private" && (
        <div className="private-controls">
          <FileUploader onUpload={handleUpload} isLoading={isBusy} chunksIndexed={state.chunksIndexed} />
          <button className="reset-btn" onClick={handleReset} disabled={isBusy}>
            Reset session
          </button>
        </div>
      )}

      <StatusBar status={state.status} message={state.statusMsg} />
      <ChatWindow messages={state.messages} />

      <footer className="input-area">
        <textarea
          className="query-input"
          placeholder={placeholder}
          maxLength={500}
          value={state.query}
          onChange={(e) => dispatch({ type: "SET_QUERY", query: e.target.value })}
          disabled={isBusy || (state.mode === "private" && !state.documentReady)}
          rows={2}
        />
        <button
          className={`send-btn ${isBusy ? "loading" : ""}`}
          onClick={handleSubmit}
          disabled={!canSend}
        >
          Start Research
        </button>
      </footer>
    </main>
  );
}
