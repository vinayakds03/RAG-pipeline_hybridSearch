# Hybrid Search Architecture

Hybrid search combines dense vector retrieval with sparse lexical retrieval (BM25) to capture both semantic meaning and exact keyword matches.

## Dense Vector Retrieval
Dense retrieval converts documents and queries into embedding vectors and ranks chunks by cosine similarity in Qdrant. It excels at paraphrases and conceptual queries even when exact wording differs.

## Sparse Retrieval with BM25
BM25 (Best Matching 25) scores chunks based on term frequency and inverse document frequency. It excels at exact identifiers, error codes (such as `ERR-429-QUOTA`), product SKUs, and rare acronyms that dense embeddings can smooth over.

## Reciprocal Rank Fusion (RRF)
Because cosine similarity and BM25 scores live on incompatible scales, Reciprocal Rank Fusion combines rankings rather than raw scores using `sum(weight / (k + rank))` with `k = 60` by default. Documents ranked highly by both retrievers rise cleanly to the top.

## Cross-Encoder Reranking
Bi-encoder embeddings score query and document independently. A cross-encoder reranker (FlashRank ONNX running `ms-marco-MiniLM-L-12-v2`) reads the query and each candidate chunk jointly to compute a much sharper relevance score before the top `k` passages are sent to the LLM.
