"""Typed application configuration loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for the production hybrid RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM & Embedding credentials
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")

    # Models
    llm_model: str = Field(default="gemini-flash-lite-latest", alias="RAG_LLM_MODEL")
    llm_temperature: float | None = Field(default=0.0, alias="RAG_LLM_TEMPERATURE")
    llm_timeout_seconds: float = Field(default=30.0, alias="RAG_LLM_TIMEOUT")
    llm_max_retries: int = Field(default=3, alias="RAG_LLM_MAX_RETRIES")

    embedding_model: str = Field(default="gemini-embedding-2", alias="RAG_EMBEDDING_MODEL")
    embedding_batch_size: int = Field(default=32, ge=1, le=256, alias="RAG_EMBEDDING_BATCH_SIZE")
    embedding_dimensions: int | None = Field(default=768, alias="RAG_EMBEDDING_DIMENSIONS")

    # Reranker (local ONNX cross-encoder via FlashRank)
    reranker_enabled: bool = Field(default=True, alias="RAG_RERANKER_ENABLED")
    reranker_model: str = Field(
        default="ms-marco-MiniLM-L-12-v2",
        alias="RAG_RERANKER_MODEL",
    )
    reranker_cache_dir: Path = Field(
        default=Path("storage/flashrank"),
        alias="RAG_RERANKER_CACHE_DIR",
    )

    # Chunking
    chunk_size: int = Field(default=800, ge=100, alias="RAG_CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, ge=0, alias="RAG_CHUNK_OVERLAP")

    # Hybrid retrieval & fusion
    dense_top_k: int = Field(default=15, ge=1, alias="RAG_DENSE_TOP_K")
    bm25_top_k: int = Field(default=15, ge=1, alias="RAG_BM25_TOP_K")
    rrf_k: int = Field(default=60, ge=1, alias="RAG_RRF_K")
    dense_weight: float = Field(default=1.0, ge=0.0, alias="RAG_DENSE_WEIGHT")
    bm25_weight: float = Field(default=1.0, ge=0.0, alias="RAG_BM25_WEIGHT")
    rerank_top_k: int = Field(default=20, ge=1, alias="RAG_RERANK_TOP_K")
    final_top_k: int = Field(default=5, ge=1, alias="RAG_FINAL_TOP_K")
    min_rerank_score: float | None = Field(default=None, alias="RAG_MIN_RERANK_SCORE")

    # Storage (set QDRANT_URL for remote/server Qdrant in production)
    storage_dir: Path = Field(default=Path("storage"), alias="RAG_STORAGE_DIR")
    qdrant_url: str | None = Field(default=None, alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="rag_documents", alias="QDRANT_COLLECTION")

    # Logging
    log_level: str = Field(default="INFO", alias="RAG_LOG_LEVEL")

    @property
    def api_key(self) -> str:
        """Resolve the Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY."""
        key = self.gemini_api_key or self.google_api_key
        if not key:
            raise ValueError(
                "Missing Gemini API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your .env file."
            )
        return key

    @property
    def qdrant_path(self) -> Path:
        return self.storage_dir / "qdrant"

    @property
    def bm25_path(self) -> Path:
        return self.storage_dir / "bm25_index.json"
