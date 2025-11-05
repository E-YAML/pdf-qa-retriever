"""Command-line interface for the Multi-PDF QA project."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from src.config import Settings, get_settings
from src.services.ingest_documents import ingest_documents
from src.services.retriever import answer_question
from src.utils.logging import DEFAULT_LOGGING_CONFIG, configure_logging


app = typer.Typer(help="Commands to manage the Multi-PDF QA workflow.")


@app.callback()
def main(  # type: ignore[empty-body]
    ctx: typer.Context,
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable debug logging output.",
    ),
) -> None:
    """CLI entrypoint that configures logging."""

    configure_logging()
    if verbose:
        DEFAULT_LOGGING_CONFIG["root"]["level"] = "DEBUG"
        configure_logging(DEFAULT_LOGGING_CONFIG)
    ctx.obj = {}


@app.command()
def ingest(
    source_dir: Optional[Path] = typer.Option(
        None,
        "--source-dir",
        path_type=Path,
        help="Directory containing PDF documents to ingest.",
    ),
    persist_dir: Optional[Path] = typer.Option(
        None,
        "--persist-dir",
        path_type=Path,
        help="Directory where the Chroma DB should be persisted.",
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Delete any existing vector store before ingestion.",
    ),
) -> None:
    """Run the PDF ingestion pipeline."""

    settings = get_settings()
    vector_store, chunks = ingest_documents(
        settings=settings,
        source_dir=source_dir,
        persist_dir=persist_dir,
        refresh=refresh,
    )
    unique_sources = {chunk.metadata.get("source") for chunk in chunks}
    persist_directory = getattr(vector_store, "_persist_directory", None) or getattr(
        vector_store, "persist_directory", None
    )
    typer.echo(
        f"Persisted {len(chunks)} chunks from {len(unique_sources)} documents "
        f"to {persist_directory}",
    )


@app.command()
def ask(
    query: str = typer.Argument(..., help="Question to ask about the ingested PDFs."),
    k: Optional[int] = typer.Option(
        None,
        "--k",
        help="Override the number of documents to retrieve.",
    ),
    show_sources: bool = typer.Option(
        True,
        "--show-sources/--hide-sources",
        help="Display the source documents used in the answer.",
    ),
) -> None:
    """Ask a question against the vector store."""

    settings = get_settings()
    if k is not None:
        settings = settings.model_copy(deep=True)
        settings.retriever.search_kwargs["k"] = k

    response = answer_question(query, settings=settings)
    answer = response.get("answer") or response.get("result")
    typer.echo(f"Answer: {answer}")

    if show_sources and response.get("sources"):
        typer.echo("\nSources:")
        for idx, source in enumerate(response["sources"], start=1):
            metadata = source.get("metadata", {})
            typer.echo(
                f"[{idx}] {metadata.get('source', 'unknown')} (page: {metadata.get('page', 'n/a')})"
            )


if __name__ == "__main__":
    app()

