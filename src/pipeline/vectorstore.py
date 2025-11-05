"""Chroma vector store helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings

from src.utils.paths import ensure_directory


def build_vector_store(
    documents: Iterable[Document],
    embeddings: Embeddings,
    persist_directory: Path,
) -> Chroma:
    """Create a Chroma vector store from the provided documents."""

    ensure_directory(persist_directory)
    return Chroma.from_documents(  # type: ignore[arg-type]
        documents=list(documents),
        embedding=embeddings,
        persist_directory=str(persist_directory),
    )


def load_vector_store(embeddings: Embeddings, persist_directory: Path) -> Chroma:
    """Load an existing Chroma vector store."""

    ensure_directory(persist_directory)
    return Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
    )

