"""The storage interface. The agent and API only talk to this, never to Postgres directly."""

from __future__ import annotations

from typing import Protocol

from docagent.models import Chunk, Document, Page, SearchHit


class DocumentStore(Protocol):
    def find_by_sha256(self, sha256: str) -> Document | None: ...

    def add_document(
        self, doc: Document, pages: list[Page], chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    def list_documents(self) -> list[Document]: ...

    def get_document(self, doc_id: str) -> Document | None: ...

    def get_pages(self, doc_id: str) -> list[Page]: ...

    def search(
        self, query_embedding: list[float], top_k: int, doc_ids: list[str] | None = None
    ) -> list[SearchHit]: ...
