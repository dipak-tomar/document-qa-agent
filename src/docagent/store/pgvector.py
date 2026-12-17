"""Postgres + pgvector store.

Why pgvector rather than a dedicated vector DB: documents, pages and vectors live in one
transactional database, so an ingest either fully happens or not at all, deletes cascade,
and metadata filters are plain SQL. It runs locally in Docker and on AWS RDS.

Indexes: HNSW with cosine distance (`<=>`) for dense search, GIN on a generated tsvector
column for keyword (full-text) search. At this data size a sequential scan would be just as
fast; the indexes are there because they are what you would run with real volumes.

Schema changes are numbered SQL files in `migrations/`, applied in order at start-up; the
applied version is recorded in `store_meta`. A database created before migrations existed
(version 0) gets 001 (a no-op there, every statement is IF NOT EXISTS) and then 002.

Metadata filters (document ids, types, dates) are WHERE clauses in the same SQL query as the
search, so the database returns the top k *matching* chunks rather than the top k overall
with some of them dropped afterwards.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from docagent.models import Chunk, Document, Page, SearchFilters, SearchHit

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
# Serialises migrations when several API processes start at once.
MIGRATION_LOCK_ID = 7_340_112

# Keyword query: an OR of the query's lexemes. Natural-language questions rarely contain
# *every* term of the passage that answers them, and plainto_tsquery / websearch_to_tsquery
# would AND all terms. The lexemes come from Postgres' own parser and stemmer (to_tsvector on
# the query text, the same 'english' configuration as the indexed column) and are cast to
# tsquery without being parsed again, so ids such as "vpn-417" stay one lexeme. Each lexeme is
# quoted for tsquery syntax (backslashes and quotes escaped). An all-stopword query gives NULL,
# which matches nothing.
_KEYWORD_QUERY_CTE = r"""
WITH q AS (
    SELECT string_agg(
        '''' || replace(replace(lexeme, '\', '\\'), '''', '''''') || '''', ' | '
    )::tsquery AS query
    FROM unnest(tsvector_to_array(to_tsvector('english'::regconfig, %(text)s))) AS lexeme
)
"""

_HIT_COLUMNS = "c.id, c.doc_id, d.filename, c.page_no, c.chunk_index, c.text"


class EmbeddingMismatchError(RuntimeError):
    pass


def migrations() -> list[tuple[int, str, str]]:
    """(version, name, sql) for every file in migrations/, in order."""
    found = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        version, _, name = path.stem.partition("_")
        found.append((int(version), name, path.read_text()))
    return found


class PgVectorStore:
    def __init__(self, database_url: str, embedding_name: str, dim: int):
        self._url = database_url
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key text PRIMARY KEY, value text NOT NULL)")
            self.schema_version = self._migrate(conn, dim)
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
            ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        # pgvector >= 0.8 can keep scanning the HNSW index until enough rows pass a filter;
        # with older versions a selective filter may return fewer than k rows from the index.
        self._iterative_scan = _version_tuple(ext[0]) >= (0, 8, 0)

    @staticmethod
    def _migrate(conn: psycopg.Connection, dim: int) -> int:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK_ID,))
            row = conn.execute("SELECT value FROM store_meta WHERE key = 'schema_version'").fetchone()
            applied = int(row[0]) if row else 0
            for version, _name, sql in migrations():
                if version > applied:
                    conn.execute(sql.replace("{dim}", str(int(dim))))
                    applied = version
            conn.execute(
                "INSERT INTO store_meta VALUES ('schema_version', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (str(applied),),
            )
        return applied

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
            doc_type=row["doc_type"],
            doc_date=row["doc_date"],
        )

    def find_by_sha256(self, sha256: str) -> Document | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = %s", (sha256,)).fetchone()
        return self._doc(row) if row else None

    def add_document(self, doc, pages, chunks, embeddings) -> None:
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO documents (id, filename, sha256, num_pages, ocr_pages, doc_type, doc_date) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (doc.id, doc.filename, doc.sha256, doc.num_pages, doc.ocr_pages, doc.doc_type, doc.doc_date),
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

    def set_metadata(self, doc_id, doc_type, doc_date) -> Document:
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE documents SET doc_type = %s, doc_date = %s WHERE id = %s RETURNING *",
                (doc_type, doc_date, doc_id),
            ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return self._doc(row)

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

    def dense_search(self, query_embedding, top_k, filters=None) -> list[SearchHit]:
        where, params = _filter_sql(filters)
        sql = (
            f"SELECT {_HIT_COLUMNS}, 1 - (c.embedding <=> %(q)s) AS score "
            f"FROM chunks c JOIN documents d ON d.id = c.doc_id {where} "
            "ORDER BY c.embedding <=> %(q)s LIMIT %(k)s"
        )
        params |= {"q": np.asarray(query_embedding, dtype=np.float32), "k": top_k}
        with self._connect() as conn, conn.transaction():
            if where and self._iterative_scan:
                conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = conn.execute(sql, params).fetchall()
        return [_hit(r) for r in rows]

    def keyword_search(self, query, top_k, filters=None) -> list[SearchHit]:
        # ts_rank with normalisation 1 divides by 1 + log(document length), so long chunks do
        # not win just by repeating terms. Ties are broken by chunk id for a stable order.
        where, params = _filter_sql(filters, extra="c.tsv @@ q.query")
        sql = (
            _KEYWORD_QUERY_CTE + f"SELECT {_HIT_COLUMNS}, ts_rank(c.tsv, q.query, 1) AS score "
            f"FROM q, chunks c JOIN documents d ON d.id = c.doc_id {where} "
            "ORDER BY score DESC, c.id LIMIT %(k)s"
        )
        params |= {"text": query, "k": top_k}
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_hit(r) for r in rows]


def _hit(row: dict) -> SearchHit:
    return SearchHit(chunk=Chunk(**{k: row[k] for k in Chunk.model_fields}), score=float(row["score"]))


def _filter_sql(filters: SearchFilters | None, extra: str | None = None) -> tuple[str, dict]:
    """WHERE clause for the metadata filters. Values are always bound parameters."""
    clauses: list[str] = [extra] if extra else []
    params: dict = {}
    if filters is not None:
        if filters.doc_ids:
            clauses.append("c.doc_id = ANY(%(doc_ids)s)")
            params["doc_ids"] = filters.doc_ids
        if filters.doc_types:
            clauses.append("d.doc_type = ANY(%(doc_types)s)")
            params["doc_types"] = filters.doc_types
        if filters.date_from:
            clauses.append("d.doc_date >= %(date_from)s")
            params["date_from"] = filters.date_from
        if filters.date_to:
            clauses.append("d.doc_date <= %(date_to)s")
            params["date_to"] = filters.date_to
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split(".")[:3] if p.isdigit())
