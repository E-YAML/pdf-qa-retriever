"""FastAPI application entrypoint for the Multi-PDF QA retriever."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_settings
from src.services.ingest_documents import ingest_documents
from src.services.retriever import answer_question
from src.utils.logging import configure_logging


app = FastAPI(title="Multi-PDF QA Retriever", version="0.1.0")


class IngestRequest(BaseModel):
    """Payload for triggering document ingestion."""

    source_dir: str | None = Field(
        default=None,
        description="Directory containing PDF documents.",
    )
    persist_dir: str | None = Field(
        default=None,
        description="Directory where the Chroma DB should be stored.",
    )
    refresh: bool = Field(default=False, description="Rebuild the vector store from scratch.")


class IngestResponse(BaseModel):
    """Response returned after ingestion."""

    chunks: int
    documents: int
    persist_directory: str


class QueryRequest(BaseModel):
    """Payload for querying the knowledge base."""

    query: str
    k: int | None = Field(default=None, description="Override the number of retrieved chunks.")
    with_sources: bool = Field(default=True, description="Return source metadata alongside the answer.")


class QueryResponse(BaseModel):
    """Response returned from the QA system."""

    answer: str
    sources: list[dict[str, object]] | None = None


@app.on_event("startup")
async def on_startup() -> None:  # pragma: no cover - FastAPI lifecycle hook
    """Initialise logging and validate settings on startup."""

    configure_logging()
    get_settings()


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Basic health check endpoint."""

    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
async def ingest_endpoint(payload: IngestRequest) -> IngestResponse:
    """Trigger ingestion of documents into the Chroma vector store."""

    settings = get_settings()
    source_dir = Path(payload.source_dir) if payload.source_dir else None
    persist_dir = Path(payload.persist_dir) if payload.persist_dir else None

    try:
        vector_store, chunks = ingest_documents(
            settings=settings,
            source_dir=source_dir,
            persist_dir=persist_dir,
            refresh=payload.refresh,
        )
    except FileNotFoundError as exc:  # pragma: no cover - direct pass-through
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    unique_sources = {chunk.metadata.get("source") for chunk in chunks}
    persist_directory = getattr(vector_store, "_persist_directory", None) or getattr(
        vector_store, "persist_directory", None
    )
    return IngestResponse(
        chunks=len(chunks),
        documents=len(unique_sources),
        persist_directory=str(Path(persist_directory).resolve()) if persist_directory else "",
    )


@app.post("/query", response_model=QueryResponse, tags=["qa"])
async def query_endpoint(payload: QueryRequest) -> QueryResponse:
    """Handle question-answering requests."""

    settings = get_settings()
    if payload.k is not None:
        settings = settings.model_copy(deep=True)
        settings.retriever.search_kwargs["k"] = payload.k

    result = answer_question(payload.query, settings=settings)
    answer = result.get("answer") or result.get("result")
    sources = result.get("sources") if payload.with_sources else None

    if answer is None:
        raise HTTPException(status_code=500, detail="LLM did not return an answer")

    return QueryResponse(answer=str(answer), sources=sources)

