"""Pydantic request and response models for the REST API."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field

SESSION_ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"


class QueryRequest(BaseModel):
    """A question for the agent."""

    question: str = Field(
        ..., min_length=1, max_length=4000, examples=["What is the refund policy?"]
    )
    session_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        min_length=1,
        max_length=128,
        pattern=SESSION_ID_PATTERN,
        description="Conversation id. Reuse it to keep context across questions; "
        "omit it to start a new conversation.",
        examples=["demo-session"],
    )


class Source(BaseModel):
    """A citation supporting the answer."""

    source: str = Field(..., description="File name of the source document.")
    page: int | None = Field(None, description="1-based page number (PDFs only).")
    snippet: str = Field("", description="Short excerpt of the cited chunk.")


class QueryResponse(BaseModel):
    """The agent's answer."""

    answer: str
    sources: list[Source]
    session_id: str
    query_type: Literal["retrieval", "summary", "chat"]


class DocumentInfo(BaseModel):
    """An ingested document."""

    name: str
    chunks: int
    pages: int | None = None
    size_bytes: int
    uploaded_at: str


class UploadFailure(BaseModel):
    """A file that could not be ingested."""

    filename: str
    error: str


class UploadResponse(BaseModel):
    """Result of a (possibly multi-file) upload."""

    uploaded: list[DocumentInfo]
    failed: list[UploadFailure] = []


class DocumentListResponse(BaseModel):
    """All ingested documents."""

    documents: list[DocumentInfo]
    total_chunks: int


class DeleteResponse(BaseModel):
    """Result of deleting a document."""

    deleted: str
    chunks_removed: int


class HealthResponse(BaseModel):
    """Service health."""

    status: Literal["ok", "degraded"]
    documents: int
    chunks: int
    llm_provider: str
    llm_model: str
    detail: str | None = None


class ErrorResponse(BaseModel):
    """Error body returned for all handled failures."""

    error: str
    detail: str
