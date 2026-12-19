# Complete Technical Deep Dive: Production Hybrid RAG Pipeline

This document explains **everything** about how this project works—from first principles and mathematical formulas to exact code paths, concurrency, persistence, failure modes, measured latencies, and how to scale it in real production environments.

> If you want a compact file-by-file directory reference instead, see [`explain.md`](explain.md).

---

## Table of Contents

1. [System Mental Model: Why Hybrid RAG?](#1-system-mental-model-why-hybrid-rag)
2. [Full Architecture & Dependency Diagrams](#2-full-architecture--dependency-diagrams)
3. [Configuration Engine (`config.py`)](#3-configuration-engine-configpy)
4. [Typed Data Contracts & Data Transformations (`schemas.py`)](#4-typed-data-contracts--data-transformations-schemaspy)
5. [Ingestion & Chunking Internals (`ingestion.py`)](#5-ingestion--chunking-internals-ingestionpy)
6. [Dense Embeddings Internals (`embeddings.py`)](#6-dense-embeddings-internals-embeddingspy)
7. [Dense Vector Store Internals (`vector_store.py`)](#7-dense-vector-store-internals-vector_storepy)
8. [BM25 Sparse Retrieval Internals (`bm25_store.py`)](#8-bm25-sparse-retrieval-internals-bm25_storepy)
9. [Weighted Reciprocal Rank Fusion (`retriever.py`)](#9-weighted-reciprocal-rank-fusion-retrieverpy)
10. [Cross-Encoder Reranking Internals (`reranker.py`)](#10-cross-encoder-reranking-internals-rerankerpy)
11. [Grounded Generation with Gemini Flash Lite (`generator.py`)](#11-grounded-generation-with-gemini-flash-lite-generatorpy)
12. [Concurrency, Thread Safety & Lifecycle (`pipeline.py`)](#12-concurrency-thread-safety--lifecycle-pipelinepy)
13. [Step-by-Step Trace of a Real Live Run](#13-step-by-step-trace-of-a-real-live-run)
14. [CLI Internals & Python SDK Patterns](#14-cli-internals--python-sdk-patterns)
15. [Offline Testing Strategy (`tests/test_pipeline.py`)](#15-offline-testing-strategy-teststest_pipelinepy)
16. [Plain Python vs LangChain LCEL Chaining](#16-plain-python-vs-langchain-lcel-chaining)
17. [Failure Modes & Troubleshooting Matrix](#17-failure-modes--troubleshooting-matrix)
18. [Production Hardening & Scaling Roadmap](#18-production-hardening--scaling-roadmap)
19. [Tuning Cheat Sheet](#19-tuning-cheat-sheet)
20. [Technical Glossary](#20-technical-glossary)

---

## 1. System Mental Model: Why Hybrid RAG?

A naive RAG system embeds text, finds the top-$k$ nearest vectors, and feeds them to an LLM. That fails in three predictable ways in production:

| Failure Mode | Why Naive Dense RAG Fails | How This Pipeline Fixes It |
| :--- | :--- | :--- |
| **Missed exact keywords** | Embeddings compress meaning into fixed vectors, smoothing over exact error codes (`ERR-429-QUOTA`), IDs, SKUs, function names, or rare acronyms. | **BM25Okapi** scores exact lexical term matches using TF-IDF + length normalization. |
| **Missed paraphrases / concepts** | Pure keyword search (BM25) fails when the user says *"run out of money"* and the document says *"insufficient quota credits"*. | **Dense Vectors** (`gemini-embedding-2` + cosine similarity) match semantic meaning across different wording. |
| **Noisy top-$k$ ranking** | Bi-encoders encode query and chunk **separately**, so they cannot compare words jointly; incompatible dense vs BM25 scores can also fight each other. | **Weighted RRF** fuses incompatible rankings fairly, then a **Cross-Encoder** (`ms-marco-MiniLM-L-12-v2`) reads `(query, passage)` **together** for sharp final relevance ordering. |
| **Slow / hallucinated answers** | Heavy thinking models add 20–40s latency, and loose prompts fabricate unsupported facts. | **Gemini Flash Lite** (`gemini-flash-lite-latest`, `temperature=0.0`) responds in ~1s with strict grounding, inline `[1]` citations, and abstention when context is missing. |

### The Retrieval Funnel

```text
Entire Corpus (N chunks)
   ├── Dense Vector Search (Qdrant cosine)  ──► Top 15 semantic candidates
   └── BM25 Sparse Search (BM25Okapi)       ──► Top 15 lexical candidates
                      │
                      ▼
        Weighted Reciprocal Rank Fusion (k=60)
                      │
                      ▼
          Up to 30 unique fused chunks
                      │  (sliced to rerank_top_k = 20)
                      ▼
       FlashRank ONNX Cross-Encoder Reranker
                      │  (optional min_rerank_score cutoff)
                      ▼
           Top 5 highest-precision chunks (final_top_k = 5)
                      │
                      ▼
        Gemini Flash Lite (grounded prompt + [1]..[5])
                      │
                      ▼
       RAGAnswer (answer, citations, contexts, timings)
```

Notice the engineering principle behind this funnel: **cheap, high-recall retrievers first; expensive, high-precision scorer second; LLM last.**

---

## 2. Full Architecture & Dependency Diagrams

### Ingestion Pipeline

```mermaid
flowchart LR
    A["Path (file or dir)"] --> B["load_and_chunk_path()"]
    B --> C["_load_file(): .txt / .md / .pdf"]
    C --> D["_normalize_text()"]
    D --> E["RecursiveCharacterTextSplitter"]
    E --> F["SHA-256 dedup + UUID5 ID"]
    F --> G["list[DocumentChunk]"]
    G --> H["GeminiEmbedder.embed_documents() (batches of 32)"]
    H --> I["QdrantVectorStore.upsert() (wait=True)"]
    G --> J["BM25Store.upsert() (atomic JSON replace)"]
```

### Query Pipeline

```mermaid
flowchart TD
    Q["User Question + optional filters"] --> T{"ThreadPoolExecutor(max_workers=2)"}
    T -->|"Thread 1 (Network I/O)"| E["embedder.embed_query(question)"]
    T -->|"Thread 2 (Local CPU)"| BM["bm25_store.search(question, top_k=15, filters)"]
    E --> QD["vector_store.search(query_vector, top_k=15, filters) [Calling Thread]"]
    QD --> RRF["reciprocal_rank_fusion(rrf_k=60, w_dense=1.0, w_bm25=1.0)"]
    BM --> RRF
    RRF --> SL["candidates = fused[:max(rerank_top_k, final_k)]"]
    SL --> RR["reranker.rerank(question, candidates, top_n=final_k)"]
    RR --> GEN{"contexts empty?"}
    GEN -->|"Yes"| AB["Return abstention message (no LLM call)"]
    GEN -->|"No"| LLM["GeminiGenerator.generate() -> response.text + citations"]
    AB --> OUT["RAGAnswer"]
    LLM --> OUT
```

### Module Dependency Graph (Strictly Layered)

```text
__init__.py (CLI) / main.py (Demo)
          │
          ▼
     pipeline.py  (RAGPipeline facade)
     ├── config.py        (Settings)
     ├── ingestion.py     (loaders + chunker)
     ├── embeddings.py    (Embedder Protocol + GeminiEmbedder)
     ├── vector_store.py  (QdrantVectorStore)
     ├── bm25_store.py    (BM25Store)
     ├── reranker.py      (Reranker Protocol + FlashRankReranker)
     ├── retriever.py     (HybridRetriever + RRF)
     └── generator.py     (AnswerGenerator Protocol + GeminiGenerator)
                 │
                 ▼
            schemas.py    (Shared Pydantic models — zero internal deps)
```

Notice there are **no circular imports**. `schemas.py` and `config.py` sit at the bottom; every other module depends only downward.

---

## 3. Configuration Engine (`src/rag/config.py`)

Uses `pydantic-settings` (`BaseSettings`) with `SettingsConfigDict`:

```python
model_config = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    extra="ignore",
    populate_by_name=True,
)
```

### Precedence Order
1. Explicit keyword arguments passed in Python: `Settings(final_top_k=3, ...)`
2. OS / shell environment variables: `$env:RAG_FINAL_TOP_K = "3"`
3. `.env` file in the working directory
4. Hardcoded defaults in `Settings`

Setting `extra="ignore"` matters because `.env` can hold unrelated keys (such as an older `OPENAI_API_KEY`) without triggering Pydantic validation errors. Setting `populate_by_name=True` allows tests and Python callers to use Python field names (`chunk_size=300`) while `.env` uses uppercase aliases (`RAG_CHUNK_SIZE=300`).

### Complete Environment Variable Reference

| Env Variable | Python Field | Default | Validation | Effect |
| :--- | :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | `gemini_api_key` | `None` | Required (or `GOOGLE_API_KEY`) | Primary Gemini API key |
| `GOOGLE_API_KEY` | `google_api_key` | `None` | Fallback | Alternate Gemini API key |
| `RAG_LLM_MODEL` | `llm_model` | `gemini-flash-lite-latest` | `str` | Chat generation model |
| `RAG_LLM_TEMPERATURE` | `llm_temperature` | `0.0` | `float \| None` | Generation randomness (`0.0` = most factual) |
| `RAG_LLM_TIMEOUT` | `llm_timeout_seconds` | `30.0` | `float` | Per-request HTTP timeout |
| `RAG_LLM_MAX_RETRIES` | `llm_max_retries` | `3` | `int` | Automatic transient retry count |
| `RAG_EMBEDDING_MODEL` | `embedding_model` | `gemini-embedding-2` | `str` | Embedding model (`gemini-embedding-001` is deprecated) |
| `RAG_EMBEDDING_BATCH_SIZE` | `embedding_batch_size` | `32` | `1..256` | Max chunks per embedding HTTP request |
| `RAG_EMBEDDING_DIMENSIONS` | `embedding_dimensions` | `768` | `int \| None` | Vector length sent to Gemini |
| `RAG_RERANKER_ENABLED` | `reranker_enabled` | `True` | `bool` | Toggle cross-encoder reranking |
| `RAG_RERANKER_MODEL` | `reranker_model` | `ms-marco-MiniLM-L-12-v2` | `str` | FlashRank ONNX model name |
| `RAG_RERANKER_CACHE_DIR` | `reranker_cache_dir` | `storage/flashrank` | `Path` | Local ONNX cache (avoids `/tmp` on Windows) |
| `RAG_CHUNK_SIZE` | `chunk_size` | `800` | `>= 100` | Target chunk size in characters |
| `RAG_CHUNK_OVERLAP` | `chunk_overlap` | `120` | `>= 0` | Character overlap between adjacent chunks |
| `RAG_DENSE_TOP_K` | `dense_top_k` | `15` | `>= 1` | Qdrant candidate count |
| `RAG_BM25_TOP_K` | `bm25_top_k` | `15` | `>= 1` | BM25 candidate count |
| `RAG_RRF_K` | `rrf_k` | `60` | `>= 1` | RRF smoothing constant |
| `RAG_DENSE_WEIGHT` | `dense_weight` | `1.0` | `>= 0.0` | Weight applied to dense reciprocal rank |
| `RAG_BM25_WEIGHT` | `bm25_weight` | `1.0` | `>= 0.0` | Weight applied to BM25 reciprocal rank |
| `RAG_RERANK_TOP_K` | `rerank_top_k` | `20` | `>= 1` | Max fused chunks sent to cross-encoder |
| `RAG_FINAL_TOP_K` | `final_top_k` | `5` | `>= 1` | Final passages passed to LLM |
| `RAG_MIN_RERANK_SCORE` | `min_rerank_score` | `None` | `float \| None` | Optional minimum cross-encoder score cutoff |
| `RAG_STORAGE_DIR` | `storage_dir` | `storage` | `Path` | Root folder for local indexes |
| `QDRANT_URL` | `qdrant_url` | `None` | `str \| None` | Set for remote Qdrant server/cloud |
| `QDRANT_API_KEY` | `qdrant_api_key` | `None` | `str \| None` | Auth key for remote Qdrant |
| `QDRANT_COLLECTION` | `qdrant_collection` | `rag_documents` | `str` | Collection name inside Qdrant |
| `RAG_LOG_LEVEL` | `log_level` | `INFO` | `str` | Python logging level |

---

## 4. Typed Data Contracts & Data Transformations (`src/rag/schemas.py`)

Every object crossing module boundaries is a Pydantic `BaseModel`, giving runtime validation, IDE autocomplete, and zero-effort JSON serialization.

### Lifecycle Transformation Example

**1. `DocumentChunk` (produced by `ingestion.py`, stored in Qdrant + BM25):**
```json
{
  "id": "e4d12f08-5a4c-5b3f-9d1a-0c7a2e9b8f44",
  "text": "BM25 (Best Matching 25) scores chunks based on term frequency...",
  "metadata": {
    "source": "data/sample_docs/hybrid_search.md",
    "filename": "hybrid_search.md",
    "chunk_index": 0,
    "content_hash": "9a1f3c7b2e04d581"
  }
}
```
For PDFs, `metadata` also includes `"page": 1` (1-indexed).

**2. `RetrievedChunk` (enriched stage by stage in `retriever.py` & `reranker.py`):**
```json
{
  "chunk": { "...": "DocumentChunk" },
  "dense_score": 0.8124,
  "bm25_score": 3.412,
  "rrf_score": 0.03278688524590164,
  "rerank_score": 0.9971,
  "dense_rank": 1,
  "bm25_rank": 1
}
```
Chunks retrieved by *only* dense search keep `bm25_score: null, bm25_rank: null`; chunks retrieved by *only* BM25 keep `dense_score: null, dense_rank: null`.

**3. `Citation` (created in `generator.py`):**
```json
{
  "ref": 1,
  "chunk_id": "e4d12f08-5a4c-5b3f-9d1a-0c7a2e9b8f44",
  "source": "data/sample_docs/hybrid_search.md",
  "page": null,
  "score": 0.9971
}
```
`score` uses `rerank_score` if reranking ran, otherwise `rrf_score`.

**4. `PipelineTimings` (measured via `time.perf_counter()`):**
Uses Python's monotonic high-resolution clock (`perf_counter`), never `time.time()` (which can jump backward on NTP adjustments).

**5. `RAGAnswer`:**
Bundles `question`, `answer`, `citations`, `contexts`, `model`, and `timings`.

---

## 5. Ingestion & Chunking Internals (`src/rag/ingestion.py`)

### 5.1 Supported Formats & Loading
- `.txt`, `.md`, `.markdown`: read with `encoding="utf-8", errors="replace"` so stray non-UTF-8 bytes become `` instead of crashing a bulk ingestion job.
- `.pdf`: parsed page-by-page using `pypdf.PdfReader`. Each non-empty page becomes its own `(cleaned_text, metadata)` section with `page` set to its 1-indexed page number. **Limitation:** `pypdf` extracts embedded text streams only; scanned image-only PDFs produce empty strings and require OCR (e.g., Tesseract, Docling, or Gemini multimodal parsing) beforehand.
- Directories are traversed recursively via `sorted(target.rglob("*"))` so chunk order and logging are deterministic across OS runs.

### 5.2 Text Normalization
```python
text = text.replace("\r\n", "\n").replace("\r", "\n")
text = re.sub(r"[ \t]+", " ", text)
text = re.sub(r"\n{3,}", "\n\n", text)
return text.strip()
```
Why this order matters:
1. Unifying line endings first guarantees `\n\n` matches Windows CRLF files.
2. Collapsing spaces/tabs removes PDF extraction artifacts (column padding, trailing spaces).
3. Capping consecutive newlines at `\n\n` preserves semantic paragraph boundaries while eliminating blank-page gaps.

### 5.3 Overlapping Chunking (`RecursiveCharacterTextSplitter`)
Separators are tried in decreasing semantic priority:
```text
"\n\n" (paragraph) -> "\n" (line) -> ". " -> "? " -> "! " -> "; " -> ", " -> " " -> "" (hard char cut)
```
How it works:
- Attempts to split by paragraphs first.
- If a resulting segment is still longer than `chunk_size` (`800` chars), recursively splits that segment using the next separator (`"\n"`, then sentences, etc.).
- Merges small adjacent splits until adding the next piece would exceed `chunk_size`, while keeping `chunk_overlap` (`120` chars) from the tail of the previous chunk at the head of the next chunk.

**Why overlap?** If a crucial sentence spans characters 780–840, overlap ensures at least one chunk captures the full thought without splitting the subject from its answer.

### 5.4 Content-Hash Deduplication & Deterministic UUID5 IDs
For each chunk:
```python
content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
dedup_key = f"{source}::{page}::{content_hash}"
```
- If `dedup_key` was already emitted in this ingestion run, it is skipped.
- The chunk ID is computed via:
  ```python
  uuid.uuid5(_CHUNK_NAMESPACE, f"{source}::{page}::{chunk_index}::{content_hash}")
  ```
- **Why UUID5 specifically?**
  1. Qdrant accepts UUID strings directly as `PointStruct.id` (arbitrary strings fail Qdrant's ID validator!).
  2. SHA-1 inside UUID5 guarantees **identical input always produces the exact same ID** across restarts and machines.
  3. Re-running `rag ingest data/sample_docs` performs an **upsert** over the same IDs instead of inserting duplicate vectors.

**Important edge case (stale chunks):** If you *edit* the top of an existing file and add a paragraph, later chunks shift their `chunk_index` and receive new UUID5 IDs. The old chunk IDs remain in Qdrant and BM25 until you delete points matching `metadata.source` before re-ingesting that file.

---

## 6. Dense Embeddings Internals (`src/rag/embeddings.py`)

### 6.1 Protocol Abstraction
`Embedder` is a structural `typing.Protocol`:
- `embed_documents(self, texts: list[str]) -> list[list[float]]`
- `embed_query(self, text: str) -> list[float]`

Any object implementing those two methods works everywhere in the pipeline—no base-class inheritance required.

### 6.2 Asymmetric Task Types
`GeminiEmbedder` instantiates **two** `GoogleGenerativeAIEmbeddings` objects sharing the same model (`gemini-embedding-2`), `SecretStr(api_key)`, and `output_dimensionality` (`768`):
- `task_type="RETRIEVAL_DOCUMENT"` for indexing chunks.
- `task_type="RETRIEVAL_QUERY"` for user questions.

Why? Queries are short and interrogative (*"How does RRF work?"*), while documents are longer and declarative. Asymmetric embedding spaces align questions directly toward the passages that *answer* them rather than passages that merely resemble the question syntactically.

### 6.3 Batching & Dimensionality
- `embed_documents()` sends slices of `batch_size=32` chunks per `batchEmbedContents` API call—fast enough to minimize HTTP overhead while staying safely under provider payload/count limits.
- `output_dimensionality=768` reduces vector memory by 4x compared to 3072-d vectors while retaining strong retrieval accuracy for general RAG workloads.
- `SecretStr` prevents the API key from accidentally showing up in tracebacks, debug prints, or log statements.

---

## 7. Dense Vector Store Internals (`src/rag/vector_store.py`)

### 7.1 Dual Mode (Local vs Remote Production)
```python
if url:
    self.client = QdrantClient(url=url, api_key=api_key)     # Remote cluster / Docker / Cloud
elif path is None:
    self.client = QdrantClient(location=":memory:")          # Ephemeral RAM
else:
    self.client = QdrantClient(path=str(resolved))           # Embedded persistent SQLite
```
Zero application code changes when migrating from local laptop development to production Qdrant Cloud/Docker—just set `QDRANT_URL` (and `QDRANT_API_KEY` if required).

### 7.2 Cosine Similarity Math
Qdrant is configured with `Distance.COSINE`:

$$\text{cosine}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \, \|\mathbf{d}\|_2} \in [-1, 1]$$

Cosine similarity measures the **angle** between two vectors rather than their raw magnitudes. Higher values mean stronger semantic alignment.

### 7.3 Safety Guards & Payload Layout
- **Dimension mismatch protection:** `_ensure_collection(vector_size)` checks `existing_params.size != vector_size` and raises a descriptive `ValueError` instead of allowing corrupt/failing inserts after a model or `RAG_EMBEDDING_DIMENSIONS` change.
- **Payload shape:**
  ```json
  { "text": "<chunk text>", "metadata": { "source": "...", "filename": "...", "page": 1 } }
  ```
- **Metadata filtering:** `_build_filter()` maps `{key: value}` to Qdrant's nested payload path `metadata.{key}` using exact `MatchValue(value=value)` inside `Filter(must=[...])` (logical AND across all passed filters).
- **Modern API:** Calls `self.client.query_points(...)` because `QdrantClient.search()` was removed in `qdrant-client 1.20.1`.
- **Read-after-write consistency:** `upsert(..., wait=True)` blocks until the upsert is committed and searchable—preventing subtle races when querying right after ingestion.

### 7.4 Concurrency Caveat
Embedded local Qdrant persists via SQLite with an exclusive file lock. Never open two instances on the same `storage/qdrant` path simultaneously, and do not share an embedded local client across worker threads during search.

---

## 8. BM25 Sparse Retrieval Internals (`src/rag/bm25_store.py`)

### 8.1 Tokenization
```python
_TOKEN_RE = re.compile(r"[a-z0-9]+")

def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())
```
- **Strengths:** Zero NLP dependencies, blazing fast, deterministic, preserves version numbers (`3`, `12`, `768`) and alphanumeric tokens (`bm25`, `err429`, `uuid5`).
- **Trade-offs:**
  - Hyphenated codes like `ERR-429-QUOTA` split into `["err", "429", "quota"]` (still matches queries containing `429` or `ERR-429-QUOTA`, though slightly less strict than keeping the compound token).
  - No stemming (`"running"` won't match `"run"`), which is intentional in hybrid RAG because dense embeddings already handle morphological/semantic similarity.

### 8.2 BM25Okapi Formula
For query $Q$ with terms $q_1, \dots, q_n$ and document $D$ of length $|D|$ in a corpus of $N$ chunks with average length $\text{avgdl}$:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where:
- $f(q_i, D)$ = term frequency of $q_i$ in chunk $D$.
- $k_1 \approx 1.5$ controls **term frequency saturation** (seeing a keyword 10 times is better than once, but not 10× better).
- $b \approx 0.75$ controls **document length normalization** (long chunks aren't unfairly favored just for having more words).
- $\text{IDF}(q_i)$ rewards **rare, informative terms** (`ERR`, `RRF`, `FlashRank`) and downweights common words (`the`, `is`, `and`).

`BM25Store.search()` drops any chunk with `score <= 0.0` (no lexical overlap at all) and applies exact-match metadata filters (`all(metadata.get(k) == v for k, v in filters.items())`).

### 8.3 Atomic JSON Persistence (Why Not `pickle`?)
`_save()` writes to `storage/bm25_index.json.tmp` and then calls `tmp_path.replace(self.path)`:
1. **Security:** `pickle.load()` executes arbitrary Python bytecode if an index file is tampered with. JSON is pure data validated through `DocumentChunk.model_validate(...)`.
2. **Crash safety:** If the process dies mid-write, only the `.tmp` file is truncated—the live `bm25_index.json` stays intact.
3. **Debuggability:** You can open `storage/bm25_index.json` directly in an editor to inspect indexed chunks and metadata.

### 8.4 Scaling Note
Because `_rebuild_index()` re-tokenizes all stored chunks in memory on every `upsert()`, embedded `BM25Store` is ideal up to **~50k–100k chunks**. Beyond that, move sparse vectors into Qdrant itself (hybrid sparse+dense collections), OpenSearch, or Elasticsearch.

---

## 9. Weighted Reciprocal Rank Fusion (`src/rag/retriever.py`)

### 9.1 Why You Cannot Just Add Dense + BM25 Scores
- Dense cosine similarity sits tightly in `[0.55, 0.90]` for most text queries.
- BM25 scores are unbounded `[0, ∞)` — one rare acronym can jump a score from `2.1` to `14.8`.
- Adding them raw lets BM25 dominate on some queries and vanish on others. Normalizing scores (min-max) is unstable on small candidate sets (`top_k = 15`).

### 9.2 The Weighted RRF Formula
RRF ignores raw magnitudes and combines **1-based ranks**:

$$\text{RRF}(d) = \sum_{r \in \{\text{dense},\,\text{bm25}\}} \frac{w_r}{k + \text{rank}_r(d)}$$

Default parameters: `k = 60`, `dense_weight = 1.0`, `bm25_weight = 1.0`.

### 9.3 Worked Numerical Example
Suppose we have 3 chunks:
- **Chunk A:** Dense rank `#2`, BM25 rank `#2` (strong in both semantic and keyword match)
- **Chunk B:** Dense rank `#1`, not in BM25 top-15 (semantic only)
- **Chunk C:** BM25 rank `#1`, not in Dense top-15 (keyword only)

With $k = 60$, $w_d = w_b = 1.0$:

| Chunk | Dense Term | BM25 Term | Total RRF Score | Final Rank |
| :--- | :--- | :--- | :--- | :--- |
| **A** | $1 / (60 + 2) = 0.01613$ | $1 / (60 + 2) = 0.01613$ | **0.03226** | **#1** |
| **B** | $1 / (60 + 1) = 0.01639$ | $0$ | `0.01639` | #2 (tie) |
| **C** | $0$ | $1 / (60 + 1) = 0.01639$ | `0.01639` | #2 (tie) |

**Result:** Chunk A wins decisively because both independent retrieval signals agree on it.

### 9.4 Tuning `rrf_k` and Weights
- Lower `rrf_k` (e.g., `20`) amplifies the gap between rank `#1` and rank `#5`.
- Higher `rrf_k` (e.g., `60–100`) smooths rank differences so consensus across retrievers matters most.
- Raise `bm25_weight` (e.g., `1.5`) for code/log/SKU-heavy corpora; raise `dense_weight` (e.g., `1.5`) for conceptual Q&A or paraphrased user queries.

---

## 10. Cross-Encoder Reranking Internals (`src/rag/reranker.py`)

### 10.1 Bi-Encoder vs Cross-Encoder
- **Bi-encoder (`gemini-embedding-2`):** Encodes `query` → vector $\mathbf{q}$ and `document` → vector $\mathbf{d}$ **independently**. Fast at scale (vectors are precomputed), but query tokens never attend directly to document tokens.
- **Cross-encoder (`ms-marco-MiniLM-L-12-v2`):** Feeds `[CLS] query [SEP] passage [SEP]` into a single transformer. Every token in the query attends directly to every token in the passage across all 12 layers, outputting a single calibrated relevance logit converted via sigmoid $\sigma(x) = \frac{1}{1 + e^{-x}} \in (0, 1)$.

### 10.2 Why FlashRank ONNX?
- Runs on **ONNX Runtime** (~22 MB model zip, ~15 MB runtime) — **no PyTorch/CUDA multi-GB install** required.
- Typical warm CPU latency for 20 short passages is ~30–100 ms.
- Stored in `storage/flashrank` (explicitly avoiding FlashRank's Unix default `/tmp`).

### 10.3 Resilience Features
1. **Lazy loading:** `_get_ranker()` imports and initializes `Ranker` only on the first query, so `rag stats` and `rag ingest` stay instant.
2. **Circuit breaker:** If loading fails once (e.g., air-gapped server without cached weights), `_load_failed = True` prevents repeated failed download attempts and logs a single warning while falling back cleanly to RRF ordering.
3. **Optional precision gate:** Setting `RAG_MIN_RERANK_SCORE` (e.g., `0.2`) discards weak candidates before they ever enter the LLM prompt, reducing hallucinations and token costs.

### 10.4 Critical Dependency Pin (`tokenizers>=0.20,<1`)
When `uv` originally resolved the latest `tokenizers` (`1.0.0`), FlashRank `0.2.10` crashed during initialization with:
```text
AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'
```
Because `tokenizers 1.0.0` removed the legacy `enable_truncation` / `enable_padding` methods, `pyproject.toml` explicitly pins `tokenizers>=0.20,<1` (resolved to `0.23.3`).

---

## 11. Grounded Generation with Gemini Flash Lite (`src/rag/generator.py`)

### 11.1 Prompt Engineering
`SYSTEM_PROMPT` enforces four strict invariants:
1. Answer **only** using the numbered passages provided.
2. Cite supporting passages inline (`[1]`, `[1][2]`).
3. Never invent facts, numbers, or citations.
4. Clearly state when the indexed context is insufficient.

The user message formats every context block with explicit source attribution:
```text
Context:
[1] Source: data/sample_docs/hybrid_search.md
<chunk 1 text>

---

[2] Source: data/sample_docs/hybrid_search.md
<chunk 2 text>

Question: How does hybrid search combine dense vectors and BM25, and why add reranking?
```

### 11.2 Key Gemini Production Choices
- **Why `gemini-flash-lite-latest`?** Earlier testing showed `gemini-flash-latest` runs with thinking enabled by default and took **~39 seconds** even on a one-word prompt. `gemini-flash-lite-latest` answered full grounded RAG prompts in **~0.9–1.2 seconds**.
- **Why `response.text.strip()` instead of `response.content`?** On current Gemini models in `langchain-google-genai`, `response.content` can return a list of structured content blocks containing a large `extras.signature` field (e.g., `[{'type': 'text', 'text': '...', 'extras': {'signature': '...'}}]`). LangChain's `AIMessage.text` property cleanly extracts only the user-facing text.
- **Empty-context short-circuit:** If retrieval returns `[]` (e.g., empty index or strict metadata filter matched nothing), `GeminiGenerator.generate()` immediately returns a safe abstention string without paying for an LLM call.
- **Hard limits:** `temperature=0.0`, `request_timeout=30.0`, and `retries=3` prevent runaway latency or flaky transient HTTP failures.

---

## 12. Concurrency, Thread Safety & Lifecycle (`src/rag/pipeline.py` & `retriever.py`)

### 12.1 Concurrency Timeline Inside `HybridRetriever.retrieve()`

```text
Time ──────────────────────────────────────────────────────────────────────────►
Calling Thread:  [spawn pool] ──────────────────── [wait embed] [Qdrant search] [RRF] [FlashRank]
Worker Thread 1:              [HTTP: Gemini embed_query (~500-630ms)..........]
Worker Thread 2:              [BM25 search (~1ms)]
```

- Query embedding (network I/O) and BM25 scoring (CPU/RAM) execute **simultaneously** in a `ThreadPoolExecutor(max_workers=2)`.
- Local embedded Qdrant runs strictly on the **calling thread** once `query_vector` resolves, avoiding SQLite cross-thread errors.

### 12.2 Dependency Injection via Protocols
`RAGPipeline.__init__()` accepts optional overrides for every layer:
```python
RAGPipeline(
    settings,
    embedder=...,
    vector_store=...,
    bm25_store=...,
    reranker=...,
    generator=...,
)
```
This lets you swap Gemini for OpenAI/Ollama, FlashRank for Cohere Rerank, or live services for offline test fakes without modifying a single line of orchestration code.

### 12.3 Context Manager Lifecycle
`with RAGPipeline(settings) as pipeline:` guarantees `vector_store.close()` runs in `__exit__`, cleanly releasing Qdrant's local SQLite file lock even if an exception occurs mid-query.

---

## 13. Step-by-Step Trace of a Real Live Run

Measured output from running `uv run main.py` against `data/sample_docs/` (Windows, Python 3.12, FlashRank model already cached):

1. `QdrantVectorStore` opened `storage\qdrant` (existing collection `rag_documents`, 768-d cosine).
2. `BM25Store` loaded **4 chunks** from `storage\bm25_index.json`.
3. `load_and_chunk_path("data/sample_docs")` loaded 2 Markdown files → **4 chunks**.
4. `GeminiEmbedder` sent 1 batched `POST .../models/gemini-embedding-2:batchEmbedContents` → `200 OK`.
5. Qdrant + BM25 upserted all 4 chunks idempotently (**total stayed 4**, zero duplicates).
6. Query *"How does hybrid search combine dense vectors and BM25, and why add reranking?"*:
   - `dense=631.2ms` (embedding network call + Qdrant cosine search)
   - `bm25=1.0ms` (local BM25Okapi scoring, overlapped with embedding)
   - `rrf=0.1ms` (weighted RRF fusion over 4 candidates)
   - `rerank=553.1ms` (includes cold ONNX model load on first query in process; warm queries inside a long-lived API server are far faster)
   - `llm=927.9ms` (`gemini-flash-lite-latest` generation with citations)
   - **`total=2112.7ms` (~2.1 seconds end-to-end)**
7. Reranker scores clearly separated relevant vs unrelated passages:
   - `[1]` `hybrid_search.md` → **`0.9971`**
   - `[2]` `hybrid_search.md` → **`0.6494`**
   - `[3]` `production_rag.md` → **`0.0134`**
   - `[4]` `production_rag.md` → **`0.0000`**
8. Output cited `[1]` and `[2]` accurately from the retrieved text with zero hallucinations.

---

## 14. CLI Internals & Python SDK Patterns

### CLI (`rag` script registered in `pyproject.toml`, forwarded by `main.py`)
```powershell
uv run main.py                                                           # Demo on data/sample_docs
uv run rag ingest data\pdfs                                              # Ingest dir or single file
uv run rag query "What is RRF?"                                          # Ask a question
uv run rag query "What is RRF?" --top-k 3 --filter filename=hybrid_search.md --show-context
uv run rag query "What is RRF?" --json                                   # Machine-readable JSON
uv run rag stats                                                         # Index counts + models
```

### Repeatable `--filter` Parsing
`action="append"` collects `--filter k1=v1 --filter k2=v2`, validates each contains `=`, trims whitespace, and passes `{"k1": "v1", "k2": "v2"}` identically to **both** Qdrant (`metadata.k1 == v1`) and BM25 (`metadata.get("k1") == v1`). Note that CLI filter values are strings; for typed filters (e.g., integer `page=2`), use the Python SDK directly.

### Python SDK Example
```python
from rag import RAGPipeline, Settings

settings = Settings(final_top_k=4, min_rerank_score=0.1)
with RAGPipeline(settings) as pipeline:
    pipeline.ingest_path("data/pdfs")
    result = pipeline.query(
        "Summarize section 2",
        filters={"filename": "manual.pdf", "page": 2},
    )
    print(result.answer)
    print(result.citations)
    print(result.timings)
```

---

## 15. Offline Testing Strategy (`tests/test_pipeline.py`)

The test suite runs in **~2.7 seconds with zero internet access and zero API spend**:

| Test | What It Proves |
| :--- | :--- |
| `test_chunk_ids_are_deterministic_and_deduplicated` | Identical content collapses to 1 chunk; repeated runs yield identical UUID5 IDs. |
| `test_reciprocal_rank_fusion_boosts_shared_documents` | Consensus doc (`rank 2` in both) beats single-retriever `rank 1` docs; tracks both ranks properly. |
| `test_end_to_end_pipeline_idempotent_and_filtered` | Uses **real** local Qdrant + **real** `BM25Store` inside pytest's `tmp_path` to prove upsert idempotency, metadata filtering (`category="ops"`), citations, timings, and reload persistence from JSON. |
| `test_load_sample_docs` | Confirms `data/sample_docs/` parses and chunks cleanly. |

Test doubles (`FakeEmbedder`, `FakeReranker`, `FakeGenerator`) isolate only network/model calls while exercising real storage, chunking, fusion, and orchestration logic.

---

## 16. Plain Python vs LangChain LCEL Chaining

This project uses **conceptual RAG chaining** in `RAGPipeline.query()` (retrieve → fuse → rerank → generate), **not** LangChain's LCEL pipe syntax (`|`, `RunnableSequence`, `create_retrieval_chain`).

LangChain is used selectively where it adds concrete value:
- `RecursiveCharacterTextSplitter` (`ingestion.py`)
- `GoogleGenerativeAIEmbeddings` (`embeddings.py`)
- `ChatGoogleGenerativeAI`, `SystemMessage`, `HumanMessage` (`generator.py`)

Why plain Python for orchestration:
- Normal, readable Python stack traces instead of nested Runnable errors.
- First-class Pydantic return types (`RAGAnswer`, `RetrievedChunk`, `PipelineTimings`).
- Straightforward dependency injection via `Protocol`s and simple offline unit tests.
- Explicit thread-safety boundaries around embedded Qdrant.

If you later add streaming, LangSmith tracing, or multi-step query rewriting/self-grading, you can wrap `RAGPipeline` inside a LangGraph graph (`langgraph` is already installed) without rewriting the core retrieval engine.

---

## 17. Failure Modes & Troubleshooting Matrix

| Symptom / Error | Root Cause | Fix |
| :--- | :--- | :--- |
| `openai.RateLimitError: 429 You have no credits remaining` | OpenAI API account has no prepaid billing credits (ChatGPT Plus is separate). | Switched to Gemini (`GEMINI_API_KEY` + `gemini-flash-lite-latest`). |
| `KeyboardInterrupt` after hanging 30–40s | `gemini-flash-latest` runs thinking by default and adds heavy latency. | Use `gemini-flash-lite-latest` (~1s) or lower `thinking_level`. |
| `FlashRank reranker unavailable ('tokenizers.Tokenizer' object has no attribute 'enable_truncation')` | `tokenizers 1.0.0` removed the method used by `flashrank 0.2.10`. | Already fixed by pinning `tokenizers>=0.20,<1` in `pyproject.toml`. |
| `ValueError: Collection 'rag_documents' has vector size X, got Y` | `RAG_EMBEDDING_DIMENSIONS` or embedding model changed after indexing. | Set a new `QDRANT_COLLECTION` name or delete `storage/` and re-ingest. |
| `ValueError: Missing Gemini API key` | Neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` is set in `.env` or environment. | Add `GEMINI_API_KEY=...` (no extra spaces around `=`) to `.env`. |
| Scanned PDF ingests `0` chunks | Image-only PDF has no embedded text stream for `pypdf`. | Add an OCR preprocessing step before `chunk_sections()`. |
| Edited doc returns outdated chunk text | Line shift changed `chunk_index` → new UUID5s added while old ones stayed. | Delete old points matching `metadata.source` (or rebuild index) on updates. |
| Qdrant file-lock error on Windows | Two processes opened `storage/qdrant` at the same time. | Close the other process or switch to server mode via `QDRANT_URL`. |
| `An environment file is configured but terminal environment injection is disabled` | Informational VS Code Python notice only. | Safe to ignore—`pydantic-settings` reads `.env` directly. |
| API key accidentally exposed in Git | `.env` not ignored. | Already prevented by `.env` in `.gitignore`; always inspect `git status` before committing. |

---

## 18. Production Hardening & Scaling Roadmap

What is **already** production-grade in this repo:
- Typed config, strict validation, dual local/remote Qdrant support
- Asymmetric batched embeddings with `SecretStr` key handling
- Idempotent UUID5 upserts + SHA-256 deduplication
- Atomic JSON BM25 persistence (no unsafe `pickle`)
- Weighted RRF + ONNX cross-encoder reranking with graceful fallback
- Strict citation grounding, empty-context short-circuit, timeouts, retries
- Per-stage latency observability (`PipelineTimings`) and offline test suite

What to add next as traffic and corpus size grow:
1. **Service Layer:** Expose `RAGPipeline` behind **FastAPI** (instantiate **once** at app startup so the FlashRank ONNX model stays warm in memory and Qdrant opens cleanly once).
2. **Distributed Storage (100k+ chunks):** Switch to remote **Qdrant** with native sparse+dense hybrid vectors (removes in-memory `BM25Store` rebuild overhead).
3. **Document Lifecycle:** Add `delete_by_source(source)` before re-ingesting modified files so edits never leave stale chunks behind.
4. **Richer PDF Parsing:** Integrate table-aware / OCR parsers (e.g., Docling, Unstructured, or Gemini multimodal extraction) for complex PDFs.
5. **Retrieval Evaluation:** Track **Recall@k**, **MRR**, **nDCG**, **Faithfulness**, and **Answer Relevance** on a labeled golden Q&A dataset (e.g., with RAGAS or custom pytest evals).
6. **Advanced RAG Patterns (when justified by evals):** Query rewriting/multi-query expansion, contextual chunk headers (prepend document title + section heading to every chunk), semantic caching, streaming SSE responses, and rate limiting.
7. **Cleanup:** `langchain-openai` is still present in `pyproject.toml` from initial OpenAI setup—run `uv remove langchain-openai` if you no longer need it.

---

## 19. Tuning Cheat Sheet

| Goal | What to Adjust |
| :--- | :--- |
| Better exact error-code / SKU recall | Increase `RAG_BM25_WEIGHT` (e.g., `1.5`) and `RAG_BM25_TOP_K` (e.g., `25`). |
| Better conceptual / paraphrase recall | Increase `RAG_DENSE_WEIGHT` (e.g., `1.5`) and `RAG_DENSE_TOP_K` (e.g., `25`). |
| Cut hallucinations on off-topic queries | Set `RAG_MIN_RERANK_SCORE=0.25` (or raise gradually while watching eval recall). |
| Handle long narrative documents | Increase `RAG_CHUNK_SIZE=1200` and `RAG_CHUNK_OVERLAP=200`. |
| Handle short FAQs / dense specs | Decrease `RAG_CHUNK_SIZE=400` and `RAG_CHUNK_OVERLAP=80`. |
| Faster responses with smaller prompts | Lower `RAG_FINAL_TOP_K=3` and `RAG_RERANK_TOP_K=12`. |
| Higher accuracy on complex multi-hop questions | Raise `RAG_RERANK_TOP_K=30`, `RAG_FINAL_TOP_K=7`, or swap `RAG_LLM_MODEL` to a stronger Gemini model. |

---

## 20. Technical Glossary

- **Bi-Encoder:** Embedding model that maps query and document separately into dense vectors for fast similarity search.
- **BM25Okapi:** Probabilistic lexical ranking algorithm balancing term frequency saturation, inverse document frequency, and document length normalization.
- **Cross-Encoder:** Transformer that reads `(query, passage)` concatenated together so tokens cross-attend directly for high-accuracy reranking.
- **Cosine Similarity:** Measures the cosine of the angle between two vectors (`1` = identical direction, `0` = orthogonal, `-1` = opposite).
- **Grounded Generation:** Constraining an LLM to answer exclusively from retrieved evidence with verifiable citations.
- **Idempotency:** Property where running the same operation multiple times (re-ingesting the same docs) leaves the system in the exact same state without duplicates.
- **ONNX Runtime:** Cross-platform inference engine that executes exported ML models (like FlashRank) fast on CPU without PyTorch.
- **RRF (Reciprocal Rank Fusion):** Rank-based merging algorithm combining lists whose raw scores live on incompatible scales.
- **UUID5:** Deterministic version-5 UUID derived by hashing a namespace UUID and a string seed, ensuring stable point IDs across runs.
