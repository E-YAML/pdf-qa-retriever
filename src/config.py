"""Application configuration models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrieverConfig(BaseModel):
    """Settings that control retrieval behaviour."""

    search_type: Literal["similarity", "mmr"] = Field(
        default="similarity",
        description="Chroma search type used when retrieving relevant documents.",
    )
    search_kwargs: dict[str, int | float] = Field(
        default_factory=lambda: {"k": 4},
        description="Arguments forwarded to the retriever search method.",
    )


class Settings(BaseSettings):
    """Application-wide configuration sourced from environment variables."""

    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    docs_source_dir: Path = Field(default=Path("./data/source"), alias="DOCS_SOURCE_DIR")
    chroma_persist_dir: Path = Field(default=Path("./data/chroma"), alias="CHROMA_PERSIST_DIR")
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)

    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def docs_source_dir_resolved(self) -> Path:
        """Return the resolved source directory path."""

        return self.docs_source_dir.expanduser().resolve()

    @property
    def chroma_persist_dir_resolved(self) -> Path:
        """Return the resolved Chroma persistence directory path."""

        return self.chroma_persist_dir.expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""

    return Settings()

