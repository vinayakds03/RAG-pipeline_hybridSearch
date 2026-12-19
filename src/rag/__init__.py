"""Production hybrid RAG pipeline package."""

from rag.config import Settings
from rag.pipeline import RAGPipeline
from rag.schemas import Citation, DocumentChunk, PipelineTimings, RAGAnswer, RetrievedChunk

__all__ = [
    "Citation",
    "DocumentChunk",
    "PipelineTimings",
    "RAGAnswer",
    "RAGPipeline",
    "RetrievedChunk",
    "Settings",
    "main",
]


def main() -> None:
    """CLI entry point for the `rag` script."""
    import argparse
    import json
    import logging

    parser = argparse.ArgumentParser(
        description="Hybrid RAG pipeline (Dense + BM25 + RRF + Rerank + Gemini Flash Lite)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Ingest a file or directory (.txt, .md, .pdf)")
    ingest_p.add_argument("path", help="Path to a document or directory of documents")

    query_p = sub.add_parser("query", help="Ask a question against the indexed documents")
    query_p.add_argument("question", help="Question to answer")
    query_p.add_argument("--top-k", type=int, default=None, help="Final contexts to pass to LLM")
    query_p.add_argument(
        "--filter",
        dest="filters",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Metadata filter (repeatable), e.g. --filter filename=rag_guide.md",
    )
    query_p.add_argument("--show-context", action="store_true", help="Print retrieved chunks")
    query_p.add_argument("--json", dest="as_json", action="store_true", help="Output JSON")

    sub.add_parser("stats", help="Show index counts and active models")

    args = parser.parse_args()
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    with RAGPipeline(settings) as pipeline:
        if args.command == "ingest":
            count = pipeline.ingest_path(args.path)
            print(f"Indexed {count} chunk(s) from {args.path}")
            print(json.dumps(pipeline.stats(), indent=2))
        elif args.command == "stats":
            print(json.dumps(pipeline.stats(), indent=2))
        elif args.command == "query":
            filter_dict = {}
            for item in args.filters:
                if "=" not in item:
                    parser.error(f"Invalid --filter '{item}'; expected KEY=VALUE")
                key, val = item.split("=", 1)
                filter_dict[key.strip()] = val.strip()

            result = pipeline.query(
                args.question,
                top_k=args.top_k,
                filters=filter_dict or None,
            )
            if args.as_json:
                print(result.model_dump_json(indent=2))
                return

            print(f"\nAnswer ({result.model}):\n{result.answer}\n")
            if result.citations:
                print("Citations:")
                for c in result.citations:
                    page_str = f" p.{c.page}" if c.page else ""
                    score_str = f" (score={c.score:.4f})" if c.score is not None else ""
                    print(f"  [{c.ref}] {c.source}{page_str}{score_str}")
            print(
                "\nTimings: "
                f"dense={result.timings.dense_ms:.1f}ms | "
                f"bm25={result.timings.bm25_ms:.1f}ms | "
                f"rrf={result.timings.fusion_ms:.1f}ms | "
                f"rerank={result.timings.rerank_ms:.1f}ms | "
                f"llm={result.timings.generation_ms:.1f}ms | "
                f"total={result.timings.total_ms:.1f}ms"
            )
            if args.show_context:
                print("\nRetrieved Contexts:")
                for i, ctx in enumerate(result.contexts, start=1):
                    print(
                        f"\n--- [{i}] rrf={ctx.rrf_score:.4f} "
                        f"dense={ctx.dense_score} bm25={ctx.bm25_score} "
                        f"rerank={ctx.rerank_score} ---"
                    )
                    print(ctx.chunk.text)
