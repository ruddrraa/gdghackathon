import time
import uuid
from fastapi import APIRouter, HTTPException, Request
from schemas import OpenQueryRequest, RAGResponse, GroundingLevel, ErrorResponse
from core import arxiv_client, llm

router = APIRouter()


@router.post("/open", response_model=RAGResponse)
async def query_open(req: OpenQueryRequest, request: Request):
    t_start = time.time()
    request_id = req.request_id or getattr(request.state, "request_id", str(uuid.uuid4()))

    try:
        chunks = arxiv_client.fetch_papers(req.query, req.top_k)
    except RuntimeError as e:
        error_str = str(e)
        code = "ARXIV_TIMEOUT" if "ARXIV_TIMEOUT" in error_str else "BACKEND_UNREACHABLE"
        raise HTTPException(
            status_code=502,
            detail=ErrorResponse(
                code=code,
                message=error_str.split(": ", 1)[-1],
                retryable=True,
            ).model_dump(),
        )

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail=ErrorResponse(
                code="ARXIV_NO_RESULTS",
                message="No papers found for this query. Try different keywords or simplify the question.",
                retryable=False,
            ).model_dump(),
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
        mode="open",
        grounding=GroundingLevel(grounding),
        latency_ms=latency,
        provider=f"ollama/{llm.OLLAMA_MODEL}",
    )
