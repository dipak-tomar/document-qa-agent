"""In-process store: brute-force cosine similarity with numpy, and BM25 for keyword search.
Used by tests, CI and the eval harness when no database is running. Same behaviour as the
pgvector store (same filters, same "at least one shared term" rule for keyword search), minus
persistence; keyword scores differ (BM25 here, ts_rank in Postgres)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from docagent.models import Chunk, Document, Page, SearchFilters, SearchHit
from docagent.retrieval.text import terms

BM25_K1, BM25_B = 1.2, 0.75


class InMemoryStore:
    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._pages: dict[str, list[Page]] = {}
        self._chunks: list[Chunk] = []
        self._vectors: list[np.ndarray] = []
        self._term_counts: list[Counter[str]] = []

    def find_by_sha256(self, sha256: str) -> Document | None:
        return next((d for d in self._docs.values() if d.sha256 == sha256), None)

    def add_document(self, doc, pages, chunks, embeddings) -> None:
        self._docs[doc.id] = doc
        self._pages[doc.id] = pages
        self._chunks.extend(chunks)
        self._vectors.extend(np.asarray(e, dtype=np.float32) for e in embeddings)
        self._term_counts.extend(Counter(terms(c.text)) for c in chunks)

    def set_metadata(self, doc_id, doc_type, doc_date) -> Document:
        # model_validate (not model_copy) so a date given as "YYYY-MM-DD" is parsed, as in Postgres
        doc = Document.model_validate(
            {**self._docs[doc_id].model_dump(), "doc_type": doc_type, "doc_date": doc_date}
        )
        self._docs[doc_id] = doc
        return doc

    def list_documents(self) -> list[Document]:
        return list(self._docs.values())

    def get_document(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def get_pages(self, doc_id: str) -> list[Page]:
        return self._pages.get(doc_id, [])

    def _allowed(self, filters: SearchFilters | None) -> list[bool]:
        if filters is None or filters.is_empty():
            return [True] * len(self._chunks)
        ok = {doc_id: filters.matches(doc) for doc_id, doc in self._docs.items()}
        return [ok[c.doc_id] for c in self._chunks]

    def dense_search(self, query_embedding, top_k, filters=None) -> list[SearchHit]:
        if not self._chunks:
            return []
        matrix = np.vstack(self._vectors)
        query = np.asarray(query_embedding, dtype=np.float32)
        # cosine similarity; vectors may not be unit length for every embedder
        scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-12)
        allowed = self._allowed(filters)
        hits: list[SearchHit] = []
        for i in np.argsort(-scores, kind="stable"):
            if allowed[i]:
                hits.append(SearchHit(chunk=self._chunks[i], score=float(scores[i])))
                if len(hits) == top_k:
                    break
        return hits

    def keyword_search(self, query, top_k, filters=None) -> list[SearchHit]:
        q_terms = set(terms(query))
        if not self._chunks or not q_terms:
            return []
        n = len(self._chunks)
        lengths = [sum(c.values()) for c in self._term_counts]
        avg_len = sum(lengths) / n or 1.0
        df = {t: sum(1 for c in self._term_counts if t in c) for t in q_terms}
        allowed = self._allowed(filters)
        scored = []
        for i, counts in enumerate(self._term_counts):
            if not allowed[i]:
                continue
            score = 0.0
            for t in q_terms:
                tf = counts.get(t, 0)
                if tf:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * lengths[i] / avg_len)
                    score += idf * tf * (BM25_K1 + 1) / norm
            if score > 0:
                scored.append((score, self._chunks[i].id, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [SearchHit(chunk=self._chunks[i], score=score) for score, _, i in scored[:top_k]]
