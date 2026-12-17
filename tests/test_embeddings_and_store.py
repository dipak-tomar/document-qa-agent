import os
from datetime import date

import numpy as np
import pytest

from docagent.embeddings import HashEmbedder
from docagent.models import Chunk, Document, Page, SearchFilters
from docagent.store.memory import InMemoryStore

needs_db = pytest.mark.skipif(
    "DOCAGENT_TEST_DATABASE_URL" not in os.environ, reason="no test database configured"
)


def test_hash_embedder_is_deterministic_and_unit_length():
    e = HashEmbedder()
    a, b = e.embed_query("annual leave policy"), e.embed_query("annual leave policy")
    assert a == b
    assert np.isclose(np.linalg.norm(a), 1.0)


def test_hash_embedder_ranks_shared_words_higher():
    e = HashEmbedder()
    q = np.array(e.embed_query("battery charge cycles"))
    near = np.array(e.embed_query("replace the battery after 300 charge cycles"))
    far = np.array(e.embed_query("parental leave is sixteen weeks"))
    assert q @ near > q @ far


DOCS = [
    # id, type, date, text
    ("a", "spec_sheet", date(2026, 2, 10), "the drone battery lasts 41 minutes"),
    ("b", "policy", date(2026, 1, 5), "employees get 22 days of leave"),
    ("c", "guide", date(2026, 5, 20), "error VPN-417 means the device certificate has expired"),
    ("d", "invoice", None, "total due for the battery charger is $5,108.40"),
]


def _fill(store, embedder):
    for doc_id, doc_type, doc_date, text in DOCS:
        doc = Document(
            id=doc_id,
            filename=f"{doc_id}.pdf",
            sha256=f"s{doc_id}",
            num_pages=1,
            doc_type=doc_type,
            doc_date=doc_date,
        )
        chunk = Chunk(
            id=f"{doc_id}:p1:c0", doc_id=doc_id, filename=doc.filename, page_no=1, chunk_index=0, text=text
        )
        store.add_document(doc, [Page(page_no=1, text=text)], [chunk], embedder.embed_documents([text]))


def _ids(hits):
    return [h.chunk.doc_id for h in hits]


def _check_store(store, embedder):
    # dense
    hits = store.dense_search(embedder.embed_query("how many minutes does the drone battery last"), top_k=2)
    assert hits[0].chunk.doc_id == "a"
    assert hits[0].score > hits[1].score
    assert store.find_by_sha256("sb").id == "b"
    assert store.get_pages("a")[0].text.startswith("the drone")

    # keyword: only chunks sharing a term, best first; identifiers match; stopwords alone match nothing
    assert _ids(store.keyword_search("VPN-417", top_k=5)) == ["c"]
    assert set(_ids(store.keyword_search("battery", top_k=5))) == {"a", "d"}
    assert store.keyword_search("what is the", top_k=5) == []
    assert _ids(store.keyword_search("expired certificate", top_k=5)) == ["c"]

    # metadata filters apply to both kinds of search
    query = embedder.embed_query("battery")
    only_b = SearchFilters(doc_ids=["b"])
    assert _ids(store.dense_search(query, top_k=5, filters=only_b)) == ["b"]
    assert _ids(store.keyword_search("battery", top_k=5, filters=only_b)) == []
    invoices = SearchFilters(doc_types=["invoice"])
    assert _ids(store.keyword_search("battery", top_k=5, filters=invoices)) == ["d"]
    since_feb = SearchFilters(date_from=date(2026, 2, 1))  # excludes b (January) and d (no date)
    assert sorted(_ids(store.dense_search(query, top_k=5, filters=since_feb))) == ["a", "c"]
    window = SearchFilters(date_from=date(2026, 2, 1), date_to=date(2026, 3, 1), doc_types=["spec_sheet"])
    assert _ids(store.dense_search(query, top_k=5, filters=window)) == ["a"]

    # metadata can be corrected later
    updated = store.set_metadata("d", "invoice", date(2026, 6, 18))
    assert updated.doc_date == date(2026, 6, 18)
    assert store.get_document("d").doc_date == date(2026, 6, 18)
    assert "d" in _ids(store.dense_search(query, top_k=5, filters=since_feb))


def test_memory_store_search_and_filter():
    store, embedder = InMemoryStore(), HashEmbedder()
    _fill(store, embedder)
    _check_store(store, embedder)


def test_memory_keyword_search_prefers_rarer_terms():
    store, embedder = InMemoryStore(), HashEmbedder()
    _fill(store, embedder)
    # "battery" appears in two chunks, "charger" in one: the chunk with both wins
    assert _ids(store.keyword_search("battery charger", top_k=5))[0] == "d"


def test_search_filters_validate_date_range():
    with pytest.raises(ValueError):
        SearchFilters(date_from=date(2026, 5, 1), date_to=date(2026, 4, 1))
    assert SearchFilters().is_empty()


def _fresh_db(url):
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, pages, documents, store_meta")


@pytest.mark.postgres
@needs_db
def test_pgvector_store_matches_memory_store_behaviour():
    from docagent.store.pgvector import EmbeddingMismatchError, PgVectorStore, migrations

    url = os.environ["DOCAGENT_TEST_DATABASE_URL"]
    _fresh_db(url)
    embedder = HashEmbedder()
    store = PgVectorStore(url, embedder.name, embedder.dim)
    assert store.schema_version == migrations()[-1][0]
    _fill(store, embedder)
    _check_store(store, embedder)
    with pytest.raises(EmbeddingMismatchError):
        PgVectorStore(url, "some-other-model", embedder.dim)


@pytest.mark.postgres
@needs_db
def test_pgvector_keyword_search_handles_quotes_and_backslashes():
    from docagent.store.pgvector import PgVectorStore

    url = os.environ["DOCAGENT_TEST_DATABASE_URL"]
    _fresh_db(url)
    embedder = HashEmbedder()
    store = PgVectorStore(url, embedder.name, embedder.dim)
    _fill(store, embedder)
    # user input goes through to_tsvector and quoting, never into the SQL text
    for query in ["it's the battery", "back\\slash battery", "'); DROP TABLE chunks; --", "a | b & !c"]:
        store.keyword_search(query, top_k=5)
    assert set(_ids(store.keyword_search("it's the battery", top_k=5))) == {"a", "d"}


@pytest.mark.postgres
@needs_db
def test_pgvector_migrates_a_database_created_before_hybrid_search():
    """A database built by the previous release (no schema_version, no tsv column, no metadata
    columns) is upgraded in place, and its existing chunks become keyword-searchable."""
    import psycopg
    from pgvector.psycopg import register_vector

    from docagent.store.pgvector import PgVectorStore, migrations

    url = os.environ["DOCAGENT_TEST_DATABASE_URL"]
    _fresh_db(url)
    embedder = HashEmbedder()
    initial_sql = migrations()[0][2].replace("{dim}", str(embedder.dim))
    with psycopg.connect(url, autocommit=True) as conn:  # what the old code created
        register_vector(conn)
        conn.execute("CREATE TABLE store_meta (key text PRIMARY KEY, value text NOT NULL)")
        conn.execute("INSERT INTO store_meta VALUES ('embedding', %s)", (f"{embedder.name}:{embedder.dim}",))
        conn.execute(initial_sql)
        conn.execute(
            "INSERT INTO documents (id, filename, sha256, num_pages) VALUES ('old', 'old.pdf', 'so', 1)"
        )
        text = "error VPN-417 means the device certificate has expired"
        conn.execute(
            "INSERT INTO chunks (id, doc_id, page_no, chunk_index, text, embedding) VALUES (%s,%s,1,0,%s,%s)",
            ("old:p1:c0", "old", text, np.asarray(embedder.embed_query(text), dtype=np.float32)),
        )

    store = PgVectorStore(url, embedder.name, embedder.dim)
    assert store.schema_version == migrations()[-1][0]
    assert _ids(store.keyword_search("VPN-417 certificate", top_k=5)) == ["old"]
    assert store.get_document("old").doc_type is None
    with psycopg.connect(url) as conn:
        indexes = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")}
    assert "chunks_tsv_gin" in indexes
    # running again is a no-op
    assert PgVectorStore(url, embedder.name, embedder.dim).schema_version == store.schema_version
