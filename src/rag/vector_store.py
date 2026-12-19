"""Persistent dense vector store backed by Qdrant (local disk or server URL)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Thin production wrapper around QdrantClient supporting local and remote modes."""

    def __init__(
        self,
        *,
        collection_name: str = "rag_documents",
        path: str | Path | None = Path("storage/qdrant"),
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
            logger.info("Connected to remote Qdrant at %s", url)
        else:
            if path is None:
                self.client = QdrantClient(location=":memory:")
            else:
                resolved = Path(path)
                resolved.mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(resolved))
                logger.info("Opened local persistent Qdrant at %s", resolved)

    def _ensure_collection(self, vector_size: int) -> None:
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            existing_params = info.config.params.vectors
            if isinstance(existing_params, VectorParams) and existing_params.size != vector_size:
                raise ValueError(
                    f"Collection '{self.collection_name}' has vector size "
                    f"{existing_params.size}, got {vector_size}. "
                    "Use a new collection name or delete the existing index."
                )
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(
            "Created Qdrant collection '%s' (dim=%d, distance=COSINE)",
            self.collection_name,
            vector_size,
        )

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        """Idempotently upsert document chunks with their dense embeddings."""
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        self._ensure_collection(len(vectors[0]))
        points = [
            PointStruct(
                id=chunk.id,
                vector=vec,
                payload={"text": chunk.text, "metadata": chunk.metadata},
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        logger.info("Upserted %d dense vector(s) into '%s'", len(points), self.collection_name)

    @staticmethod
    def _build_filter(filters: dict[str, Any] | None) -> Filter | None:
        if not filters:
            return None
        conditions = [
            FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value))
            for key, value in filters.items()
        ]
        return Filter(must=conditions)

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Run cosine similarity search and return (chunk, score) pairs."""
        if not self.client.collection_exists(self.collection_name):
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=self._build_filter(filters),
            limit=top_k,
            with_payload=True,
        )

        results: list[tuple[DocumentChunk, float]] = []
        for point in response.points:
            payload = point.payload or {}
            chunk = DocumentChunk(
                id=str(point.id),
                text=str(payload.get("text", "")),
                metadata=dict(payload.get("metadata", {})),
            )
            results.append((chunk, float(point.score)))
        return results

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def close(self) -> None:
        self.client.close()
