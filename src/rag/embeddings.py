"""Embedding provider abstraction with Gemini batched embeddings."""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol implemented by embedding backends."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    """Batched Google Gemini embedding wrapper using task-specific embeddings."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2",
        batch_size: int = 32,
        output_dimensionality: int | None = 768,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self._secret = SecretStr(api_key)
        self._output_dimensionality = output_dimensionality

        common = {
            "model": model,
            "api_key": self._secret,
            "output_dimensionality": output_dimensionality,
        }
        self._doc_client = GoogleGenerativeAIEmbeddings(
            task_type="RETRIEVAL_DOCUMENT",
            **common,
        )
        self._query_client = GoogleGenerativeAIEmbeddings(
            task_type="RETRIEVAL_QUERY",
            **common,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            logger.debug(
                "Embedding document batch %d-%d of %d with %s",
                start + 1,
                start + len(batch),
                len(texts),
                self.model,
            )
            vectors.extend(self._doc_client.embed_documents(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._query_client.embed_query(text)
