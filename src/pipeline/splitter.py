"""Document chunking utilities."""

from __future__ import annotations

from typing import Iterable

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]

try:  # pragma: no cover - compatibility shim
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover
    from langchain.text_splitter import (  # type: ignore[no-redef]
        RecursiveCharacterTextSplitter,
    )


def get_text_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """Instantiate a recursive text splitter with sensible defaults."""

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )


def split_documents(
    documents: Iterable[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split documents into chunks using the configured parameters."""

    splitter = get_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(list(documents))

