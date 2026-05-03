from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal
from enum import Enum


class GroundingLevel(str, Enum):
    GROUNDED = "grounded"
    WEAK = "weak"
    NOT_FOUND = "not_found"


class ContextChunk(BaseModel):
    text: str
    source_title: str
    source_url: str
    authors: str
    relevance_score: Optional[float] = None
    page_number: Optional[int] = None


class OpenQueryRequest(BaseModel):
    query: str
    request_id: str
    top_k: int = Field(default=3, ge=1, le=5)

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Query cannot be empty.")
        if len(v) > 500:
            raise ValueError("Query too long (max 500 characters).")
        return v


class PrivateQueryRequest(BaseModel):
    query: str
    session_id: str
    request_id: str
    top_k: int = Field(default=10, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Query cannot be empty.")
        if len(v) > 500:
            raise ValueError("Query too long.")
        return v


class RAGResponse(BaseModel):
    answer: str
    chunks: list[ContextChunk]
    mode: Literal["open", "private"]
    grounding: GroundingLevel
    latency_ms: float
    provider: str


class IngestResponse(BaseModel):
    session_id: str
    chunks_indexed: int
    filename: str


class HealthResponse(BaseModel):
    ok: bool
    ollama: str
    model: str
    model_available: bool


class ErrorResponse(BaseModel):
    code: str
    message: str
    retryable: bool
