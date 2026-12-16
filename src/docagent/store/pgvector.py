"""Postgres + pgvector store.

Why pgvector rather than a dedicated vector DB: documents, pages and vectors live in one
transactional database, so an ingest either fully happens or not at all, deletes cascade,
and metadata filters (doc_ids) are plain SQL. It runs locally in Docker and on AWS RDS.

Index: HNSW with cosine distance (`<=>`). At this data size a sequential scan would be just
as fast; the index is there because it is what you would run with real volumes.
"""

from __future__ import annotations

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from docagent.models import Chunk, Document, Page, SearchHit

SCHEMA = """
CREATE TABLE IF NOT EXISTS store_meta (key text PRIMARY KEY, value text NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    filename text NOT NULL,
    sha256 text NOT NULL UNIQUE,
    num_pages int NOT NULL,
    ocr_pages int[] NOT NULL DEFAULT '{{}}',
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no int NOT NULL,
    text text NOT NULL,
    ocr boolean NOT NULL DEFAULT false,
    PRIMARY KEY (doc_id, page_no)
);
CREATE TABLE IF NOT EXISTS chunks (
    id text PRIMARY KEY,
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no int NOT NULL,
    chunk_index int NOT NULL,
    text text NOT NULL,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks (doc_id);
"""


class EmbeddingMismatchError(RuntimeError):
    pass


class PgVectorStore:
    def __init__(self, database_url: str, embedding_name: str, dim: int):
        self._url = database_url
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(SCHEMA.format(dim=dim))
            # The vector column has a fixed dimension, and vectors from different models are not
            # comparable. Record which embedder filled the table and refuse to mix them.
            row = conn.execute("SELECT value FROM store_meta WHERE key = 'embedding'").fetchone()
            current = f"{embedding_name}:{dim}"
            if row is None:
                conn.execute("INSERT INTO store_meta VALUES ('embedding', %s)", (current,))
            elif row[0] != current:
                raise EmbeddingMismatchError(
                    f"database was built with embeddings {row[0]!r} but the service is configured "
                    f"for {current!r}. Re-create the database (make db-reset) or change the config."
                )

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._url, row_factory=dict_row)
        register_vector(conn)
        return conn

    @staticmethod
    def _doc(row: dict) -> Document:
        return Document(
            id=row["id"],
            filename=row["filename"],
            sha256=row["sha256"],
            num_pages=row["num_pages"],
            ocr_pages=list(row["ocr_pages"] or []),
        )

    def find_by_sha256(self, sha256: str) -> Document | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = %s", (sha256,)).fetchone()
        return self._doc(row) if row else None

    def add_document(self, doc, pages, chunks, embeddings) -> None:
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO documents (id, filename, sha256, num_pages, ocr_pages) VALUES (%s,%s,%s,%s,%s)",
                (doc.id, doc.filename, doc.sha256, doc.num_pages, doc.ocr_pages),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO pages (doc_id, page_no, text, ocr) VALUES (%s,%s,%s,%s)",
                    [(doc.id, p.page_no, p.text, p.ocr) for p in pages],
                )
                cur.executemany(
                    "INSERT INTO chunks (id, doc_id, page_no, chunk_index, text, embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s)",
                    [
                        (c.id, c.doc_id, c.page_no, c.chunk_index, c.text, np.asarray(e, dtype=np.float32))
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    def list_documents(self) -> list[Document]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at").fetchall()
        return [self._doc(r) for r in rows]

    def get_document(self, doc_id: str) -> Document | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = %s", (doc_id,)).fetchone()
        return self._doc(row) if row else None

    def get_pages(self, doc_id: str) -> list[Page]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT page_no, text, ocr FROM pages WHERE doc_id = %s ORDER BY page_no", (doc_id,)
            ).fetchall()
        return [Page(**r) for r in rows]

    def search(self, query_embedding, top_k, doc_ids=None) -> list[SearchHit]:
        sql = (
            "SELECT c.id, c.doc_id, d.filename, c.page_no, c.chunk_index, c.text, "
            "       1 - (c.embedding <=> %(q)s) AS score "
            "FROM chunks c JOIN documents d ON d.id = c.doc_id "
            + ("WHERE c.doc_id = ANY(%(doc_ids)s) " if doc_ids else "")
            + "ORDER BY c.embedding <=> %(q)s LIMIT %(k)s"
        )
        params = {"q": np.asarray(query_embedding, dtype=np.float32), "k": top_k, "doc_ids": doc_ids}
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            SearchHit(chunk=Chunk(**{k: r[k] for k in Chunk.model_fields}), score=float(r["score"]))
            for r in rows
        ]
