"""Persistent BM25 sparse lexical index with atomic JSON persistence."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from rag.schemas import DocumentChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for technical docs and prose."""
    return _TOKEN_RE.findall(text.lower())


class BM25Store:
    """In-memory BM25Okapi index persisted atomically as JSON (no unsafe pickle)."""

    def __init__(self, path: str | Path | None = Path("storage/bm25_index.json")) -> None:
        self.path = Path(path) if path is not None else None
        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._chunk_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

        if self.path and self.path.exists():
            self._load()

    def _rebuild_index(self) -> None:
        self._chunk_ids = list(self._chunks_by_id.keys())
        self._tokenized_corpus = [tokenize(self._chunks_by_id[cid].text) for cid in self._chunk_ids]
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def _load(self) -> None:
        assert self.path is not None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        for item in data.get("chunks", []):
            chunk = DocumentChunk.model_validate(item)
            self._chunks_by_id[chunk.id] = chunk
        self._rebuild_index()
        logger.info("Loaded BM25 index with %d chunk(s) from %s", len(self._chunk_ids), self.path)

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [self._chunks_by_id[cid].model_dump() for cid in self._chunk_ids]}
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.path)

    def upsert(self, chunks: list[DocumentChunk]) -> None:
        """Idempotently add or update chunks and persist the BM25 corpus."""
        if not chunks:
            return
        for chunk in chunks:
            self._chunks_by_id[chunk.id] = chunk
        self._rebuild_index()
        self._save()
        logger.info("Indexed %d chunk(s) into BM25 (total=%d)", len(chunks), len(self._chunk_ids))

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        return all(metadata.get(key) == value for key, value in filters.items())

    def search(
        self,
        query: str,
        *,
        top_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Score corpus chunks with BM25 and return the top positive matches."""
        if self._bm25 is None or not self._chunk_ids:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self._chunks_by_id[self._chunk_ids[idx]]
            if not self._matches_filters(chunk.metadata, filters):
                continue
            results.append((chunk, score))
            if len(results) >= top_k:
                break
        return results

    def count(self) -> int:
        return len(self._chunk_ids)
