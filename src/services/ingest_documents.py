"""Ingestion service orchestrating the end-to-end pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]
from langchain_community.vectorstores import Chroma

from src.config import Settings, get_settings
from src.pipeline.embedder import get_embeddings
from src.pipeline.loader import load_pdfs
from src.pipeline.splitter import split_documents
from src.pipeline.vectorstore import build_vector_store
from src.utils.logging import get_logger
from src.utils.paths import ensure_directory


LOGGER = get_logger(__name__)


def _resolve_source_dir(settings: Settings, source_dir: Path | None) -> Path:
    directory = source_dir or settings.docs_source_dir_resolved
    return ensure_directory(directory)


def _resolve_persist_dir(settings: Settings, persist_dir: Path | None) -> Path:
    directory = persist_dir or settings.chroma_persist_dir_resolved
    return ensure_directory(directory)


def ingest_documents(
    *,
    settings: Settings | None = None,
    source_dir: Path | None = None,
    persist_dir: Path | None = None,
    refresh: bool = False,
) -> tuple[Chroma, list[Document]]:
    """Ingest documents from disk into the Chroma vector store."""

    settings = settings or get_settings()
    target_source_dir = _resolve_source_dir(settings, source_dir)
    target_persist_dir = _resolve_persist_dir(settings, persist_dir)

    if refresh and target_persist_dir.exists():
        LOGGER.info("Refreshing vector store at %s", target_persist_dir)
        shutil.rmtree(target_persist_dir)
        ensure_directory(target_persist_dir)

    raw_documents = load_pdfs(target_source_dir)
    if not raw_documents:
        msg = f"No PDF documents found in {target_source_dir}"
        raise FileNotFoundError(msg)

    LOGGER.info(
        "Splitting %s documents into chunks (chunk_size=%s, chunk_overlap=%s)",
        len(raw_documents),
        settings.chunk_size,
        settings.chunk_overlap,
    )
    chunked_documents = split_documents(
        documents=raw_documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    embeddings = get_embeddings(settings)
    vector_store = build_vector_store(
        documents=chunked_documents,
        embeddings=embeddings,
        persist_directory=target_persist_dir,
    )
    # Chroma 0.4.x+ automatically persists on creation, no manual persist() needed
    LOGGER.info(
        "Ingestion completed with %s chunks persisted to %s",
        len(chunked_documents),
        target_persist_dir,
    )

    return vector_store, chunked_documents

