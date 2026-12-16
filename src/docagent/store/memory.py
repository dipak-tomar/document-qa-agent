"""In-process store: brute-force cosine similarity with numpy. Used by tests, CI and the eval
harness when no database is running. Same behaviour as the pgvector store, minus persistence."""

from __future__ import annotations

import numpy as np

from docagent.models import Chunk, Document, Page, SearchHit


class InMemoryStore:
    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._pages: dict[str, list[Page]] = {}
        self._chunks: list[Chunk] = []
        self._vectors: list[np.ndarray] = []

    def find_by_sha256(self, sha256: str) -> Document | None:
        return next((d for d in self._docs.values() if d.sha256 == sha256), None)

    def add_document(self, doc, pages, chunks, embeddings) -> None:
        self._docs[doc.id] = doc
        self._pages[doc.id] = pages
        self._chunks.extend(chunks)
        self._vectors.extend(np.asarray(e, dtype=np.float32) for e in embeddings)

    def list_documents(self) -> list[Document]:
        return list(self._docs.values())

    def get_document(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def get_pages(self, doc_id: str) -> list[Page]:
        return self._pages.get(doc_id, [])

    def search(self, query_embedding, top_k, doc_ids=None) -> list[SearchHit]:
        if not self._chunks:
            return []
        matrix = np.vstack(self._vectors)
        query = np.asarray(query_embedding, dtype=np.float32)
        # cosine similarity; vectors may not be unit length for every embedder
        scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-12)
        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        for i in order:
            chunk = self._chunks[i]
            if doc_ids and chunk.doc_id not in doc_ids:
                continue
            hits.append(SearchHit(chunk=chunk, score=float(scores[i])))
            if len(hits) == top_k:
                break
        return hits
