"""Runtime configuration, read from environment variables (or a local .env file).

Everything that differs between a laptop, CI and AWS lives here, so the rest of the code
never reads os.environ directly.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["offline", "ollama", "openai", "anthropic", "openrouter"]
EmbeddingProvider = Literal["hash", "fastembed", "openai"]
StoreBackend = Literal["memory", "pgvector"]
RetrievalMode = Literal["dense", "keyword", "hybrid"]
RerankerName = Literal["none", "lexical", "llm"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCAGENT_", env_file=".env", extra="ignore")

    # --- LLM -------------------------------------------------------------------------------
    # "offline" needs no model at all: a deterministic extractive answerer (used by tests and CI).
    llm_provider: LLMProvider = "offline"
    llm_model: str = ""  # empty -> provider default, see docagent.llm.DEFAULT_MODELS
    llm_temperature: float = 0.0
    ollama_base_url: str = "http://localhost:11434"
    # OpenRouter exposes many models behind one OpenAI-compatible API; we talk to it with the
    # OpenAI client and a different base URL.
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("OPENROUTER_API_KEY", "DOCAGENT_OPENROUTER_API_KEY")
    )
    # OpenAI / Anthropic keys are read by their SDKs from OPENAI_API_KEY / ANTHROPIC_API_KEY.

    # --- Embeddings ------------------------------------------------------------------------
    # "hash" is a dependency-free lexical embedding (fast, deterministic, good for tests).
    # "fastembed" runs a small local ONNX model (BAAI/bge-small-en-v1.5), no API key needed.
    embedding_provider: EmbeddingProvider = "hash"
    embedding_model: str = ""  # empty -> provider default

    # --- Storage ---------------------------------------------------------------------------
    store: StoreBackend = "memory"
    database_url: str = "postgresql://docagent:docagent@localhost:5432/docagent"

    # --- Ingestion / retrieval -------------------------------------------------------------
    chunk_size: int = 700  # characters
    chunk_overlap: int = 120
    ocr_enabled: bool = True
    ocr_min_chars: int = 25  # a page with fewer extractable characters is treated as scanned
    ocr_dpi: int = 200
    ocr_max_pages: int = 30  # OCR is slow (~1-3 s/page); cap it per document
    top_k: int = 5
    # dense = pgvector cosine; keyword = Postgres full-text (BM25 in the memory store);
    # hybrid = both, fused with reciprocal rank fusion. Each can be overridden per request.
    retrieval_mode: RetrievalMode = "dense"
    candidate_k: int = 20  # candidates per retriever before fusion / reranking
    rrf_k: int = 60  # reciprocal rank fusion constant
    # none | lexical (local, deterministic) | llm (uses the configured chat model; costs a call)
    reranker: RerankerName = "none"
    # Rewrite the question into a search query with the chat model before the first search.
    query_rewrite: bool = False
    max_agent_steps: int = 3  # tool-calling rounds the agent may take after the initial retrieval
    max_upload_mb: int = 20

    # --- API -------------------------------------------------------------------------------
    # If set, every endpoint except /health requires the header `X-API-Key: <value>`.
    api_key: SecretStr | None = None

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_key_means_disabled(cls, value):
        # DOCAGENT_API_KEY= (empty, as docker compose passes it when unset) must not become
        # a valid empty password.
        return None if value is None or str(value).strip() == "" else value


@lru_cache
def get_settings() -> Settings:
    return Settings()
