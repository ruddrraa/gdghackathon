from sentence_transformers import SentenceTransformer
import numpy as np
import re
import os
from schemas import ContextChunk

# Load embedding model once at module import
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
SIMILARITY_THRESHOLD = 0.22
LEXICAL_OVERLAP_MIN = 0.08
LEXICAL_MIN_MATCHES = 2


def _read_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _read_float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


MAX_CONTEXT_CHUNKS = _read_int_env("MAX_CONTEXT_CHUNKS", 10)
TARGET_AVG_SCORE = _read_float_env("TARGET_AVG_SCORE", 0.85)


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3}


def _passes_lexical_gate(query_words: set[str], chunk_text: str) -> bool:
    if not query_words:
        return False
    chunk_words = _tokenize(chunk_text)
    common = query_words & chunk_words
    if len(query_words) <= 3:
        return len(common) >= 1
    if len(common) >= LEXICAL_MIN_MATCHES:
        return True
    overlap = len(common) / max(len(query_words), 1)
    return overlap >= LEXICAL_OVERLAP_MIN

# In-memory session store: session_id -> list of chunk dicts with embeddings
SESSION_STORE: dict[str, dict] = {}


def index_chunks(session_id: str, chunks: list[dict]) -> None:
    """Embeds and stores chunks for a session."""
    texts = [c["text"] for c in chunks]
    embeddings = EMBED_MODEL.encode(texts, normalize_embeddings=True)
    SESSION_STORE[session_id] = {
        "chunks": chunks,
        "embeddings": embeddings,
    }


def retrieve_chunks(session_id: str, query: str, top_k: int = 3) -> list[ContextChunk]:
    """
    Retrieves top_k most relevant chunks for a query.
    Raises KeyError if session not found.
    Returns empty list if all scores are below threshold.
    """
    if session_id not in SESSION_STORE:
        raise KeyError(f"SESSION_NOT_FOUND: Session '{session_id}' not found. Upload a document first.")

    store = SESSION_STORE[session_id]
    if not store["chunks"]:
        return []

    query_emb = EMBED_MODEL.encode([query], normalize_embeddings=True)[0]
    embeddings = store["embeddings"]
    scores = embeddings @ query_emb
    candidate_count = max(top_k * 3, 8)
    top_indices = np.argsort(scores)[::-1][:candidate_count]
    max_score = float(scores[top_indices[0]]) if len(top_indices) > 0 else 0.0
    max_chunks = max(1, min(top_k, MAX_CONTEXT_CHUNKS))

    def normalize_score(score_value: float) -> float:
        if max_score <= 0:
            return 0.0
        return score_value / max_score

    def build_result(index: int) -> ContextChunk:
        chunk = store["chunks"][index]
        norm_score = normalize_score(float(scores[index]))
        return ContextChunk(
            text=chunk["text"],
            source_title=chunk["file_name"],
            source_url="",
            authors="Uploaded by user",
            relevance_score=round(norm_score, 3),
            page_number=chunk.get("page_number"),
        )

    selected_indices: list[int] = []
    avg_sum = 0.0

    def try_add_index(index: int) -> bool:
        nonlocal avg_sum
        norm_score = normalize_score(float(scores[index]))
        if not selected_indices:
            if norm_score < TARGET_AVG_SCORE:
                return False
            selected_indices.append(index)
            avg_sum += norm_score
            return True
        new_avg = (avg_sum + norm_score) / (len(selected_indices) + 1)
        if new_avg >= TARGET_AVG_SCORE:
            selected_indices.append(index)
            avg_sum += norm_score
            return True
        return False

    for i in top_indices:
        if float(scores[i]) < SIMILARITY_THRESHOLD:
            continue
        try_add_index(i)
        if len(selected_indices) >= max_chunks:
            break

    if not selected_indices:
        query_words = _tokenize(query)
        for i in top_indices:
            if len(selected_indices) >= max_chunks:
                break
            chunk = store["chunks"][i]
            if _passes_lexical_gate(query_words, chunk["text"]):
                try_add_index(i)

    return [build_result(i) for i in selected_indices]


def delete_session(session_id: str) -> bool:
    if session_id in SESSION_STORE:
        del SESSION_STORE[session_id]
        return True
    return False
