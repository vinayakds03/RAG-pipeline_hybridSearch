"""Cross-encoder reranking backed by FlashRank (local ONNX runtime)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from rag.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """Protocol implemented by reranking backends."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]: ...


class FlashRankReranker:
    """Lazy-loaded ONNX cross-encoder reranker with graceful RRF fallback."""

    def __init__(
        self,
        *,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: str | Path = Path("storage/flashrank"),
        enabled: bool = True,
        min_score: float | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.min_score = min_score
        self._ranker = None
        self._load_failed = False

    def _get_ranker(self):
        if self._ranker is not None:
            return self._ranker
        if self._load_failed:
            return None
        try:
            from flashrank import Ranker

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Loading FlashRank reranker model '%s' (cache=%s)",
                self.model_name,
                self.cache_dir,
            )
            self._ranker = Ranker(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
            return self._ranker
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            self._load_failed = True
            logger.warning(
                "FlashRank reranker unavailable (%s); falling back to RRF ordering.",
                exc,
            )
            return None

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_n <= 0:
            return []
        if not self.enabled:
            return candidates[:top_n]

        ranker = self._get_ranker()
        if ranker is None:
            return candidates[:top_n]

        from flashrank import RerankRequest

        passages = [
            {"id": item.chunk.id, "text": item.chunk.text, "meta": item.chunk.metadata}
            for item in candidates
        ]
        by_id = {item.chunk.id: item for item in candidates}

        ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
        reranked: list[RetrievedChunk] = []
        for entry in ranked:
            item = by_id.get(str(entry["id"]))
            if item is None:
                continue
            score = float(entry["score"])
            if self.min_score is not None and score < self.min_score:
                continue
            reranked.append(item.model_copy(update={"rerank_score": score}))
            if len(reranked) >= top_n:
                break
        return reranked
