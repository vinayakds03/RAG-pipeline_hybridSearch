"""High-level production RAG pipeline facade."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from rag.bm25_store import BM25Store
from rag.config import Settings
from rag.embeddings import Embedder, GeminiEmbedder
from rag.generator import AnswerGenerator, GeminiGenerator
from rag.ingestion import chunk_texts, load_and_chunk_path
from rag.reranker import FlashRankReranker, Reranker
from rag.retriever import HybridRetriever
from rag.schemas import PipelineTimings, RAGAnswer, RetrievedChunk
from rag.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end hybrid RAG pipeline (Dense + BM25 + RRF + Rerank + Gemini Flash Lite)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        vector_store: QdrantVectorStore | None = None,
        bm25_store: BM25Store | None = None,
        reranker: Reranker | None = None,
        generator: AnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or GeminiEmbedder(
            api_key=self.settings.api_key,
            model=self.settings.embedding_model,
            batch_size=self.settings.embedding_batch_size,
            output_dimensionality=self.settings.embedding_dimensions,
        )
        self.vector_store = vector_store or QdrantVectorStore(
            collection_name=self.settings.qdrant_collection,
            path=None if self.settings.qdrant_url else self.settings.qdrant_path,
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
        )
        self.bm25_store = bm25_store or BM25Store(path=self.settings.bm25_path)
        self.reranker = reranker or FlashRankReranker(
            model_name=self.settings.reranker_model,
            cache_dir=self.settings.reranker_cache_dir,
            enabled=self.settings.reranker_enabled,
            min_score=self.settings.min_rerank_score,
        )
        self.generator = generator or GeminiGenerator(
            api_key=self.settings.api_key,
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            timeout_seconds=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
        )
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
            reranker=self.reranker,
            dense_top_k=self.settings.dense_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            rrf_k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            bm25_weight=self.settings.bm25_weight,
            rerank_top_k=self.settings.rerank_top_k,
            final_top_k=self.settings.final_top_k,
        )

    def ingest_path(self, path: str | Path) -> int:
        """Load, chunk, embed, and index a file or directory into Qdrant + BM25."""
        chunks = load_and_chunk_path(
            path,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return 0
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.upsert(chunks, vectors)
        self.bm25_store.upsert(chunks)
        return len(chunks)

    def ingest_texts(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> int:
        """Chunk, embed, and index in-memory strings into Qdrant + BM25."""
        chunks = chunk_texts(
            texts,
            metadatas,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return 0
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.upsert(chunks, vectors)
        self.bm25_store.upsert(chunks)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedChunk], PipelineTimings]:
        """Run hybrid retrieval (dense + BM25 + RRF + reranking) without LLM generation."""
        return self.retriever.retrieve(query, top_k=top_k, filters=filters)

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RAGAnswer:
        """Retrieve, rerank, and generate a cited answer using Gemini Flash Lite."""
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        t_total = time.perf_counter()
        contexts, timings = self.retrieve(question, top_k=top_k, filters=filters)

        t_gen = time.perf_counter()
        answer, citations = self.generator.generate(question, contexts)
        timings.generation_ms = round((time.perf_counter() - t_gen) * 1000, 2)
        timings.total_ms = round((time.perf_counter() - t_total) * 1000, 2)

        return RAGAnswer(
            question=question,
            answer=answer,
            citations=citations,
            contexts=contexts,
            model=self.generator.model,
            timings=timings,
        )

    def stats(self) -> dict[str, Any]:
        """Return index counts and active model configuration."""
        return {
            "dense_vectors": self.vector_store.count(),
            "bm25_chunks": self.bm25_store.count(),
            "collection": self.settings.qdrant_collection,
            "llm_model": self.generator.model,
            "embedding_model": self.settings.embedding_model,
            "reranker_model": self.settings.reranker_model,
            "reranker_enabled": self.settings.reranker_enabled,
        }

    def close(self) -> None:
        self.vector_store.close()

    def __enter__(self) -> RAGPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
