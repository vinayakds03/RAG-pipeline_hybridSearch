"""Grounded answer generator powered by Gemini Flash Lite."""

from __future__ import annotations

from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

from rag.schemas import Citation, RetrievedChunk

SYSTEM_PROMPT = """You are a precise, production RAG assistant.
Answer the user's question using ONLY the numbered context passages provided below.

Rules:
1. Cite supporting passages inline using bracketed numbers like [1] or [1][2].
2. Never invent facts, numbers, or citations that are not present in the context.
3. If the context does not contain enough information to answer, clearly state that you do not have enough information in the provided documents.
4. Keep the answer concise, accurate, and directly focused on the question."""


class AnswerGenerator(Protocol):
    """Protocol implemented by LLM answer generators."""

    model: str

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> tuple[str, list[Citation]]: ...


def _build_context_block(contexts: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
    blocks: list[str] = []
    citations: list[Citation] = []
    for ref, item in enumerate(contexts, start=1):
        source = str(item.chunk.metadata.get("source", "unknown"))
        page = item.chunk.metadata.get("page")
        page_int = int(page) if isinstance(page, int) else None
        header = f"[{ref}] Source: {source}" + (f" (page {page_int})" if page_int else "")
        blocks.append(f"{header}\n{item.chunk.text}")
        citations.append(
            Citation(
                ref=ref,
                chunk_id=item.chunk.id,
                source=source,
                page=page_int,
                score=item.rerank_score if item.rerank_score is not None else item.rrf_score,
            )
        )
    return "\n\n---\n\n".join(blocks), citations


class GeminiGenerator:
    """Gemini Flash Lite grounded generator with inline citations."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-flash-lite-latest",
        temperature: float | None = 0.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self._llm = ChatGoogleGenerativeAI(
            model=model,
            api_key=SecretStr(api_key),
            temperature=temperature,
            request_timeout=timeout_seconds,
            retries=max_retries,
        )

    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
    ) -> tuple[str, list[Citation]]:
        if not contexts:
            return (
                "I could not find any relevant information in the indexed documents to answer that question.",
                [],
            )

        context_block, citations = _build_context_block(contexts)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context:\n{context_block}\n\nQuestion: {question}"),
        ]
        response = self._llm.invoke(messages)
        return response.text.strip(), citations
