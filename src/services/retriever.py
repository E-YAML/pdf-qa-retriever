"""Retrieval and question-answering services."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

try:  # pragma: no cover - compatibility shim
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.schema import Document  # type: ignore[no-redef]
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from src.config import Settings, get_settings
from src.pipeline.embedder import get_embeddings
from src.pipeline.vectorstore import load_vector_store
from src.utils.logging import get_logger


LOGGER = get_logger(__name__)


def _extract_query(inputs: Mapping[str, Any]) -> str:
    """Extract the query string from chain inputs."""

    for key in ("query", "question", "input"):
        value = inputs.get(key)
        if isinstance(value, str):
            return value
    msg = "Input payload must contain a query string"
    raise KeyError(msg)


def _join_context(documents: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)


class SimpleRetrievalChain:
    """Minimal retrieval chain compatible with LangChain 1.x."""

    def __init__(self, *, llm: ChatOpenAI, prompt: PromptTemplate, retriever: Any) -> None:
        self._llm = llm
        self._prompt = prompt
        self._retriever = retriever

    def __call__(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        query = _extract_query(inputs)
        # In LangChain 1.x, retrievers are Runnable and use invoke() instead of get_relevant_documents()
        try:
            documents = self._retriever.invoke(query)
        except AttributeError:
            # Fallback for older interfaces
            documents = self._retriever.get_relevant_documents(query)  # type: ignore[attr-defined]
        context = _join_context(documents)
        rendered_prompt = self._prompt.format(context=context, question=query)
        # ChatOpenAI.invoke() expects a list of messages in LangChain 1.x
        messages = [HumanMessage(content=rendered_prompt)]
        response = self._llm.invoke(messages)
        answer = getattr(response, "content", str(response))
        return {
            "answer": answer,
            "result": answer,
            "source_documents": documents,
        }


DEFAULT_PROMPT_TEMPLATE = PromptTemplate.from_template(
    """You are an AI assistant that answers questions based on the provided context.
If the answer cannot be determined from the context, say you do not know.

Context:
{context}

Question: {question}

Answer:"""
)


def get_chat_model(settings: Settings) -> ChatOpenAI:
    """Instantiate the chat model used for QA."""

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        temperature=settings.temperature,
    )


def get_vector_store(
    *,
    settings: Settings,
    persist_dir: Path | None = None,
) -> Chroma:
    """Load a persisted Chroma vector store."""

    embeddings = get_embeddings(settings)
    directory = persist_dir or settings.chroma_persist_dir_resolved
    LOGGER.info("Loading vector store from %s", directory)
    return load_vector_store(embeddings=embeddings, persist_directory=directory)


def build_retrieval_chain(
    *,
    settings: Settings,
    vector_store: Chroma | None = None,
    prompt: PromptTemplate | None = None,
) -> SimpleRetrievalChain:
    """Construct a retrieval chain from configuration and optional prompt."""

    vector_store = vector_store or get_vector_store(settings=settings)
    retriever = vector_store.as_retriever(
        search_type=settings.retriever.search_type,
        search_kwargs=settings.retriever.search_kwargs,
    )
    llm = get_chat_model(settings)
    prompt = prompt or DEFAULT_PROMPT_TEMPLATE

    LOGGER.info(
        "Initialising retrieval chain with search_type=%s, search_kwargs=%s",
        settings.retriever.search_type,
        settings.retriever.search_kwargs,
    )

    return SimpleRetrievalChain(llm=llm, prompt=prompt, retriever=retriever)


def answer_question(
    query: str,
    *,
    settings: Settings | None = None,
    vector_store: Chroma | None = None,
) -> dict[str, Any]:
    """Answer a question using the retrieval chain and include sources."""

    settings = settings or get_settings()
    chain = build_retrieval_chain(settings=settings, vector_store=vector_store)
    LOGGER.info("Running retrieval for query: %s", query)
    response: dict[str, Any] = chain({"query": query})

    # Normalise response keys across LangChain versions.
    if "source_documents" in response:
        response["sources"] = [
            {
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in response["source_documents"]
        ]
    if "result" in response and "answer" not in response:
        response["answer"] = response["result"]
    return response

