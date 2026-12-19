"""Document loading, normalization, and deterministic overlapping chunking."""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag.schemas import DocumentChunk

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
_CHUNK_NAMESPACE = uuid.UUID("a3f9d2b1-7c4e-4b88-9d21-6e0f5b2a1c3d")


def _normalize_text(text: str) -> str:
    """Collapse noisy whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _make_chunk_id(source: str, chunk_index: int, content_hash: str) -> str:
    """Generate a deterministic UUID string for idempotent upserts."""
    seed = f"{source}::{chunk_index}::{content_hash}"
    return str(uuid.uuid5(_CHUNK_NAMESPACE, seed))


def _load_file(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Load a single file into (text, metadata) sections."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}' for {path}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    source = str(path.as_posix())
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        sections: list[tuple[str, dict[str, Any]]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _normalize_text(raw)
            if cleaned:
                sections.append(
                    (cleaned, {"source": source, "filename": path.name, "page": page_num})
                )
        return sections

    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = _normalize_text(raw)
    if not cleaned:
        return []
    return [(cleaned, {"source": source, "filename": path.name})]


def chunk_sections(
    sections: list[tuple[str, dict[str, Any]]],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split text sections into overlapping, deduplicated DocumentChunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks: list[DocumentChunk] = []
    seen_hashes: set[str] = set()

    for text, base_meta in sections:
        source = str(base_meta.get("source", "inline"))
        page = base_meta.get("page")
        for idx, piece in enumerate(splitter.split_text(text)):
            cleaned = piece.strip()
            if not cleaned:
                continue
            content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
            dedup_key = f"{source}::{page}::{content_hash}"
            if dedup_key in seen_hashes:
                continue
            seen_hashes.add(dedup_key)

            meta = dict(base_meta)
            meta["chunk_index"] = idx
            meta["content_hash"] = content_hash

            chunks.append(
                DocumentChunk(
                    id=_make_chunk_id(f"{source}::{page}", idx, content_hash),
                    text=cleaned,
                    metadata=meta,
                )
            )
    return chunks


def load_and_chunk_path(
    path: str | Path,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Load a file or recursively load all supported files under a directory."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Ingestion path does not exist: {target}")

    files: list[Path]
    if target.is_file():
        files = [target]
    else:
        files = sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    if not files:
        logger.warning("No supported documents found at %s", target)
        return []

    all_sections: list[tuple[str, dict[str, Any]]] = []
    for file_path in files:
        sections = _load_file(file_path)
        logger.info("Loaded %d section(s) from %s", len(sections), file_path)
        all_sections.extend(sections)

    chunks = chunk_sections(
        all_sections,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    logger.info("Produced %d chunk(s) from %d file(s)", len(chunks), len(files))
    return chunks


def chunk_texts(
    texts: list[str],
    metadatas: list[dict[str, Any]] | None = None,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Chunk raw in-memory strings with optional parallel metadata dicts."""
    if metadatas is not None and len(metadatas) != len(texts):
        raise ValueError("metadatas length must match texts length")

    sections: list[tuple[str, dict[str, Any]]] = []
    for i, text in enumerate(texts):
        cleaned = _normalize_text(text)
        if not cleaned:
            continue
        meta = dict(metadatas[i]) if metadatas else {"source": f"memory:{i}"}
        meta.setdefault("source", f"memory:{i}")
        sections.append((cleaned, meta))

    return chunk_sections(sections, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
