"""Core data models for documents, retrieval results, and grounded answers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single indexed text chunk with deterministic ID and metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk returned by hybrid retrieval with transparent stage scores."""

    chunk: DocumentChunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None


class Citation(BaseModel):
    """Source citation mapped to a bracketed reference number in the answer."""

    ref: int
    chunk_id: str
    source: str
    page: int | None = None
    score: float | None = None


class PipelineTimings(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class RAGAnswer(BaseModel):
    """Final response returned by the RAG pipeline."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[RetrievedChunk] = Field(default_factory=list)
    model: str
    timings: PipelineTimings = Field(default_factory=PipelineTimings)
