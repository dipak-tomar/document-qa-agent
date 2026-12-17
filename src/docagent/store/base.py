"""The storage interface. The agent and API only talk to this, never to Postgres directly."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from docagent.models import Chunk, Document, Page, SearchFilters, SearchHit


class DocumentStore(Protocol):
    def find_by_sha256(self, sha256: str) -> Document | None: ...

    def add_document(
        self, doc: Document, pages: list[Page], chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    def set_metadata(self, doc_id: str, doc_type: str | None, doc_date: date | None) -> Document: ...

    def list_documents(self) -> list[Document]: ...

    def get_document(self, doc_id: str) -> Document | None: ...

    def get_pages(self, doc_id: str) -> list[Page]: ...

    def dense_search(
        self, query_embedding: list[float], top_k: int, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        """Nearest chunks by cosine similarity of embeddings."""
        ...

    def keyword_search(self, query: str, top_k: int, filters: SearchFilters | None = None) -> list[SearchHit]:
        """Chunks that share at least one term with the query, best keyword score first."""
        ...
