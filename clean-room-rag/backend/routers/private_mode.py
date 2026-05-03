import time
import uuid
import os
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from schemas import (
    PrivateQueryRequest, RAGResponse, IngestResponse,
    GroundingLevel, ErrorResponse
)
from core import ingestion, retrieval, llm

router = APIRouter()

MAX_FILE_BYTES = 20 * 1024 * 1024  # 20MB
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/markdown",
    "text/x-tex",
    "application/x-tex",
}
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".tex"}


def is_allowed_upload(file: UploadFile) -> bool:
    content_type = file.content_type or ""
    if content_type in ALLOWED_MIME_TYPES:
        return True
    ext = os.path.splitext(file.filename or "")[1].lower()
    if content_type in {"application/octet-stream", "binary/octet-stream", ""} and ext in ALLOWED_EXTENSIONS:
        return True
    return False


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form(default=""),
):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    if not is_allowed_upload(file):
        raise HTTPException(
            status_code=415,
            detail=ErrorResponse(
                code="FILE_TYPE_UNSUPPORTED",
                message=f"Only PDF, DOCX, TXT, MD/MARKDOWN, and TEX are accepted. Got: {file.content_type}",
                retryable=False,
            ).model_dump(),
        )

    contents = await file.read()

    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=ErrorResponse(
                code="FILE_TOO_LARGE",
                message=f"File exceeds 20MB. Got: {len(contents) // 1024}KB",
                retryable=False,
            ).model_dump(),
        )

    try:
        chunks, new_session_id = ingestion.ingest_document(
            file_bytes=contents,
            filename=file.filename or "document",
            content_type=file.content_type,
        )
    except ValueError as e:
        error_str = str(e)
        code = "INGESTION_NO_TEXT" if "INGESTION_NO_TEXT" in error_str else "INGESTION_PARSE_ERROR"
        raise HTTPException(
            status_code=422,
            detail=ErrorResponse(
                code=code,
                message=error_str.split(": ", 1)[-1],
                retryable=False,
            ).model_dump(),
        )

    # Use provided session_id or the new one
    active_session = session_id if session_id else new_session_id
    retrieval.index_chunks(active_session, chunks)

    return IngestResponse(
        session_id=active_session,
        chunks_indexed=len(chunks),
        filename=file.filename or "document",
    )


@router.post("/query", response_model=RAGResponse)
async def query_private(req: PrivateQueryRequest, request: Request):
    t_start = time.time()

    try:
        chunks = retrieval.retrieve_chunks(req.session_id, req.query, req.top_k)
    except KeyError as e:
        raise HTTPException(
            status_code=404,
            detail=ErrorResponse(
                code="SESSION_NOT_FOUND",
                message="Session not found. Please upload your document again.",
                retryable=False,
            ).model_dump(),
        )

    if not chunks:
        latency = round((time.time() - t_start) * 1000, 1)
        return RAGResponse(
            answer=llm.NOT_FOUND_ANSWER,
            chunks=[],
            mode="private",
            grounding=GroundingLevel.NOT_FOUND,
            latency_ms=latency,
            provider=f"ollama/{llm.OLLAMA_MODEL}",
        )

    try:
        answer, grounding = llm.generate(req.query, chunks)
    except RuntimeError as e:
        error_str = str(e)
        code = "OLLAMA_UNREACHABLE" if "OLLAMA_UNREACHABLE" in error_str else "LLM_TIMEOUT"
        raise HTTPException(
            status_code=503,
            detail=ErrorResponse(
                code=code,
                message=error_str.split(": ", 1)[-1],
                retryable=True,
            ).model_dump(),
        )

    latency = round((time.time() - t_start) * 1000, 1)
    return RAGResponse(
        answer=answer,
        chunks=chunks,
        mode="private",
        grounding=GroundingLevel(grounding),
        latency_ms=latency,
        provider=f"ollama/{llm.OLLAMA_MODEL}",
    )


@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    deleted = retrieval.delete_session(session_id)
    return {"deleted": deleted, "session_id": session_id}
