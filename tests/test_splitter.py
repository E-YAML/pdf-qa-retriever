"""Tests for the text splitting pipeline."""

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]

from src.pipeline.splitter import split_documents


def test_split_documents_respects_chunk_size() -> None:
    """Ensure chunking respects the configured chunk size."""

    document = Document(page_content="a" * 1500)
    chunks = split_documents([document], chunk_size=500, chunk_overlap=0)

    assert len(chunks) == 3
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)

