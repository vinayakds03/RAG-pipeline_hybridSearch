# Production Hybrid RAG Pipeline

A modular Retrieval-Augmented Generation (RAG) pipeline combining **dense vector search (Qdrant)**, **sparse lexical search (BM25)**, **weighted Reciprocal Rank Fusion (RRF)**, **ONNX cross-encoder reranking (FlashRank)**, and **grounded answer generation with Gemini Flash Lite**.

## Architecture

```text
Documents (.txt, .md, .markdown, .pdf)
  └─ normalize + RecursiveCharacterTextSplitter (800 / 120 overlap)
  └─ SHA-256 dedup + deterministic UUID5 IDs (idempotent upserts)
       ├─► Gemini Embeddings (gemini-embedding-2, 768-d, RETRIEVAL_DOCUMENT) ──► Qdrant
       └─► Tokenizer ──────────────────────────────────────────────────────────► BM25Okapi (JSON)

Query
  ├─► Dense Search (Qdrant cosine, RETRIEVAL_QUERY) ─┐  (embed + BM25 run concurrently)
  ├─► BM25 Lexical Search ───────────────────────────┘
  └─► Weighted Reciprocal Rank Fusion (k=60)
  └─► Cross-Encoder Reranker (FlashRank ONNX: ms-marco-MiniLM-L-12-v2)
  └─► Gemini Flash Lite (gemini-flash-lite-latest, strict grounding + [1][2] citations)
```

For a detailed breakdown of every file in the repository, see [explain.md](explain.md).

## Features

- **Hybrid Retrieval:** Combines semantic similarity (Qdrant cosine) with exact lexical matching (BM25Okapi) via weighted RRF.
- **Local Cross-Encoder Reranking:** Runs `ms-marco-MiniLM-L-12-v2` on ONNX Runtime via FlashRank (no PyTorch required) with graceful RRF fallback.
- **Grounded Generation:** Uses `gemini-flash-lite-latest` with strict inline citations (`[1]`, `[2]`), request timeouts, and retries.
- **Idempotent Ingestion:** Supports `.txt`, `.md`, `.markdown`, and `.pdf` files with deterministic UUID5 chunk IDs and content-hash deduplication.
- **Metadata Filtering & Observability:** Filter by metadata keys across both Qdrant and BM25, and inspect per-stage latency timings (`dense_ms`, `bm25_ms`, `fusion_ms`, `rerank_ms`, `generation_ms`, `total_ms`).
- **Typed Config & Dual Storage:** Configured via `.env` (`pydantic-settings`). Runs locally on disk by default (`storage/qdrant` + `storage/bm25_index.json`) or against a remote Qdrant cluster via `QDRANT_URL`.

## Setup

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment variables
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
```

*(On Windows PowerShell, use `Copy-Item .env.example .env`.)*

## Usage

```bash
# Run the demo (ingests data/sample_docs and runs a sample query)
uv run main.py

# Ingest your own files or folder (.txt, .md, .pdf)
uv run rag ingest path/to/docs

# Query with optional metadata filters, contexts, or JSON output
uv run rag query "How does RRF work?" --filter filename=hybrid_search.md --show-context
uv run rag query "How does RRF work?" --json

# Check index counts and active models
uv run rag stats
```

## Testing

The test suite runs completely offline using deterministic fakes with real local Qdrant and BM25 storage:

```bash
uv run pytest -v
```

## License

Add your preferred license here.
