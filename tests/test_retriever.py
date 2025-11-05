"""Tests for retrieval utilities."""

from typing import Any, Dict

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]

from src.config import Settings
from src.services import retriever


class DummyChain:
    """A stub chain that mimics RetrievalQA output."""

    def __call__(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert payload == {"query": "What?"}
        return {
            "result": "Because.",
            "source_documents": [
                Document(page_content="content", metadata={"source": "file.pdf", "page": 1})
            ],
        }


def test_answer_question_normalises_output(monkeypatch) -> None:
    """Ensure answer_question returns unified response keys."""

    monkeypatch.setattr(retriever, "build_retrieval_chain", lambda **_: DummyChain())

    settings = Settings(
        openai_api_key="test-key",
        docs_source_dir="./data/source",
        chroma_persist_dir="./data/chroma",
    )

    result = retriever.answer_question("What?", settings=settings)

    assert result["answer"] == "Because."
    assert result["sources"][0]["metadata"]["source"] == "file.pdf"

