"""Unit and integration tests for the hybrid RAG pipeline."""

from __future__ import annotations

import math
from pathlib import Path

from rag.bm25_store import BM25Store
from rag.config import Settings
from rag.ingestion import chunk_texts, load_and_chunk_path
from rag.pipeline import RAGPipeline
from rag.retriever import reciprocal_rank_fusion
from rag.schemas import Citation, DocumentChunk, RetrievedChunk
from rag.vector_store import QdrantVectorStore

VOCAB = ("hybrid", "bm25", "dense", "vector", "rerank", "gemini", "err429", "qdrant", "chunk", "rrf")


class FakeEmbedder:
    """Deterministic bag-of-keywords embedder for fast offline testing."""

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(term)) + 1e-3 for term in VOCAB]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakeReranker:
    """Deterministic reranker that boosts exact term overlap."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        q_terms = set(query.lower().split())
        scored = []
        for item in candidates:
            overlap = sum(1 for t in q_terms if t in item.chunk.text.lower())
            scored.append(item.model_copy(update={"rerank_score": float(overlap) + item.rrf_score}))
        scored.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        return scored[:top_n]


class FakeGenerator:
    """Offline generator returning deterministic inline citations."""

    model = "fake-gemini-flash-lite"

    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
    ) -> tuple[str, list[Citation]]:
        if not contexts:
            return "No context found.", []
        citations = [
            Citation(
                ref=i,
                chunk_id=ctx.chunk.id,
                source=str(ctx.chunk.metadata.get("source", "unknown")),
                score=ctx.rerank_score,
            )
            for i, ctx in enumerate(contexts, start=1)
        ]
        return f"Grounded answer for '{question}' [1].", citations


def test_chunk_ids_are_deterministic_and_deduplicated() -> None:
    text = "Hybrid search combines dense vector retrieval and BM25 lexical scoring."
    first = chunk_texts([text, text], [{"source": "doc.md"}, {"source": "doc.md"}])
    second = chunk_texts([text], [{"source": "doc.md"}])

    assert len(first) == 1
    assert first[0].id == second[0].id


def test_reciprocal_rank_fusion_boosts_shared_documents() -> None:
    a = DocumentChunk(id="a", text="shared doc")
    b = DocumentChunk(id="b", text="dense only")
    c = DocumentChunk(id="c", text="bm25 only")

    fused = reciprocal_rank_fusion(
        dense_results=[(b, 0.9), (a, 0.8)],
        bm25_results=[(c, 5.0), (a, 4.0)],
        rrf_k=60,
    )

    assert fused[0].chunk.id == "a"
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 2
    assert fused[0].rrf_score > fused[1].rrf_score


def test_end_to_end_pipeline_idempotent_and_filtered(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        chunk_size=300,
        chunk_overlap=40,
        final_top_k=2,
        gemini_api_key="test-key",
    )
    vector_store = QdrantVectorStore(collection_name="test_rag", path=settings.qdrant_path)
    bm25_store = BM25Store(path=settings.bm25_path)

    with RAGPipeline(
        settings,
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        bm25_store=bm25_store,
        reranker=FakeReranker(),
        generator=FakeGenerator(),
    ) as pipeline:
        docs = [
            "Hybrid search fuses dense vector similarity with BM25 using RRF.",
            "Error code ERR429 happens when API quota credits are exhausted.",
            "FlashRank reranks candidates before Gemini Flash Lite generates answers.",
        ]
        metas = [
            {"source": "search.md", "category": "retrieval"},
            {"source": "errors.md", "category": "ops"},
            {"source": "rerank.md", "category": "retrieval"},
        ]

        assert pipeline.ingest_texts(docs, metas) == 3
        # Re-ingesting the same content is idempotent.
        assert pipeline.ingest_texts(docs, metas) == 3
        stats = pipeline.stats()
        assert stats["dense_vectors"] == 3
        assert stats["bm25_chunks"] == 3

        result = pipeline.query("What causes ERR429?", filters={"category": "ops"})
        assert len(result.contexts) == 1
        assert result.contexts[0].chunk.metadata["source"] == "errors.md"
        assert result.citations[0].ref == 1
        assert "[1]" in result.answer
        assert result.timings.total_ms >= 0.0

    # Reload BM25 from disk to confirm atomic JSON persistence.
    reloaded = BM25Store(path=settings.bm25_path)
    assert reloaded.count() == 3


def test_load_sample_docs() -> None:
    chunks = load_and_chunk_path("data/sample_docs", chunk_size=400, chunk_overlap=50)
    assert len(chunks) >= 2
