"""Hybrid retriever combining Dense Vector search, BM25, RRF fusion, and Reranking."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from rag.bm25_store import BM25Store
from rag.embeddings import Embedder
from rag.reranker import Reranker
from rag.schemas import DocumentChunk, PipelineTimings, RetrievedChunk
from rag.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    dense_results: list[tuple[DocumentChunk, float]],
    bm25_results: list[tuple[DocumentChunk, float]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse rankings using weighted Reciprocal Rank Fusion."""
    fused: dict[str, RetrievedChunk] = {}

    for rank, (chunk, score) in enumerate(dense_results, start=1):
        rrf_contrib = dense_weight / (rrf_k + rank)
        existing = fused.get(chunk.id)
        if existing is None:
            fused[chunk.id] = RetrievedChunk(
                chunk=chunk,
                dense_score=score,
                dense_rank=rank,
                rrf_score=rrf_contrib,
            )
        else:
            existing.dense_score = score
            existing.dense_rank = rank
            existing.rrf_score += rrf_contrib

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        rrf_contrib = bm25_weight / (rrf_k + rank)
        existing = fused.get(chunk.id)
        if existing is None:
            fused[chunk.id] = RetrievedChunk(
                chunk=chunk,
                bm25_score=score,
                bm25_rank=rank,
                rrf_score=rrf_contrib,
            )
        else:
            existing.bm25_score = score
            existing.bm25_rank = rank
            existing.rrf_score += rrf_contrib

    return sorted(fused.values(), key=lambda item: item.rrf_score, reverse=True)


class HybridRetriever:
    """Two-stage hybrid retrieval: (Dense + BM25 -> RRF) -> Cross-Encoder Rerank."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: QdrantVectorStore,
        bm25_store: BM25Store,
        reranker: Reranker,
        dense_top_k: int = 15,
        bm25_top_k: int = 15,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        rerank_top_k: int = 20,
        final_top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rerank_top_k = rerank_top_k
        self.final_top_k = final_top_k

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedChunk], PipelineTimings]:
        """Run dense + BM25 search, RRF fusion, and cross-encoder reranking."""
        timings = PipelineTimings()
        final_k = top_k or self.final_top_k

        # Run query embedding network I/O concurrently with local BM25 scoring.
        # Local Qdrant SQLite access stays on the calling thread for thread safety.
        t_embed_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            bm25_start = time.perf_counter()
            bm25_future = pool.submit(
                self.bm25_store.search,
                query,
                top_k=self.bm25_top_k,
                filters=filters,
            )
            embed_future = pool.submit(self.embedder.embed_query, query)

            bm25_results = bm25_future.result()
            timings.bm25_ms = round((time.perf_counter() - bm25_start) * 1000, 2)
            query_vector = embed_future.result()

        dense_results = self.vector_store.search(
            query_vector,
            top_k=self.dense_top_k,
            filters=filters,
        )
        timings.dense_ms = round((time.perf_counter() - t_embed_start) * 1000, 2)

        t_fusion = time.perf_counter()
        fused = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            bm25_weight=self.bm25_weight,
        )
        candidates = fused[: max(self.rerank_top_k, final_k)]
        timings.fusion_ms = round((time.perf_counter() - t_fusion) * 1000, 2)

        t_rerank = time.perf_counter()
        results = self.reranker.rerank(query, candidates, top_n=final_k)
        timings.rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)

        logger.info(
            "Hybrid retrieval complete: dense=%d bm25=%d fused=%d final=%d "
            "(dense=%.1fms bm25=%.1fms rrf=%.1fms rerank=%.1fms)",
            len(dense_results),
            len(bm25_results),
            len(fused),
            len(results),
            timings.dense_ms,
            timings.bm25_ms,
            timings.fusion_ms,
            timings.rerank_ms,
        )
        return results, timings
