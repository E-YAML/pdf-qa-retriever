"""Tests for document ingestion service."""

from pathlib import Path

import pytest

from src.config import Settings
from src.services.ingest_documents import ingest_documents


def test_ingest_documents_raises_when_no_pdfs(tmp_path: Path) -> None:
    """Ensure we error when no PDF files are present."""

    chroma_dir = tmp_path / "chroma"
    settings = Settings(
        openai_api_key="test-key",
        docs_source_dir=tmp_path,
        chroma_persist_dir=chroma_dir,
        chunk_size=500,
        chunk_overlap=0,
        llm_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
    )

    with pytest.raises(FileNotFoundError):
        ingest_documents(settings=settings, source_dir=tmp_path)

