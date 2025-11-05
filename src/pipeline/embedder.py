"""Embedding factory helpers."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from src.config import Settings


def get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """Instantiate OpenAI embeddings configured for persistence."""

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )

