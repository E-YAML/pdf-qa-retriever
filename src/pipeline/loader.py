"""Document loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

from src.utils.logging import get_logger
from src.utils.paths import ensure_directory


LOGGER = get_logger(__name__)


def load_pdfs(source_dir: Path) -> list[Document]:
    """Load PDF documents from the given directory."""

    ensure_directory(source_dir)
    loader = DirectoryLoader(
        str(source_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    docs = loader.load()
    LOGGER.info("Loaded %s documents from %s", len(docs), source_dir)
    return docs


def load_document_paths(source_dir: Path) -> Iterable[Path]:
    """Return an iterable of document paths for inspection or ingestion."""

    ensure_directory(source_dir)
    return sorted(source_dir.rglob("*.pdf"))

