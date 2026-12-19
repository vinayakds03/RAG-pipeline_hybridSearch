"""Runnable entry point and quick demo for the hybrid RAG pipeline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from rag import RAGPipeline, Settings
from rag import main as cli_main


def run_demo() -> None:
    """Ingest sample docs and run one hybrid RAG query with Gemini Flash Lite."""
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    sample_dir = Path("data/sample_docs")
    with RAGPipeline(settings) as pipeline:
        if sample_dir.exists():
            indexed = pipeline.ingest_path(sample_dir)
            print(f"Indexed {indexed} chunk(s) from {sample_dir}")

        question = "How does hybrid search combine dense vectors and BM25, and why add reranking?"
        result = pipeline.query(question)

        print(f"\nQuestion: {result.question}")
        print(f"\nAnswer ({result.model}):\n{result.answer}\n")
        if result.citations:
            print("Citations:")
            for c in result.citations:
                page = f" p.{c.page}" if c.page else ""
                score = f" (score={c.score:.4f})" if c.score is not None else ""
                print(f"  [{c.ref}] {c.source}{page}{score}")
        print(
            "\nTimings: "
            f"dense={result.timings.dense_ms:.1f}ms | "
            f"bm25={result.timings.bm25_ms:.1f}ms | "
            f"rrf={result.timings.fusion_ms:.1f}ms | "
            f"rerank={result.timings.rerank_ms:.1f}ms | "
            f"llm={result.timings.generation_ms:.1f}ms | "
            f"total={result.timings.total_ms:.1f}ms"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli_main()
    else:
        run_demo()
