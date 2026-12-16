import os

import numpy as np
import pytest

from docagent.embeddings import HashEmbedder
from docagent.models import Chunk, Document, Page
from docagent.store.memory import InMemoryStore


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


def _fill(store, embedder):
    doc_a = Document(id="a", filename="a.pdf", sha256="sa", num_pages=1)
    doc_b = Document(id="b", filename="b.pdf", sha256="sb", num_pages=1)
    for doc, text in (
        (doc_a, "the drone battery lasts 41 minutes"),
        (doc_b, "employees get 22 days of leave"),
    ):
        chunk = Chunk(
            id=f"{doc.id}:p1:c0", doc_id=doc.id, filename=doc.filename, page_no=1, chunk_index=0, text=text
        )
        store.add_document(doc, [Page(page_no=1, text=text)], [chunk], embedder.embed_documents([text]))


def _check_store(store, embedder):
    hits = store.search(embedder.embed_query("how long does the battery last"), top_k=2)
    assert hits[0].chunk.doc_id == "a"
    assert hits[0].score > hits[1].score
    only_b = store.search(embedder.embed_query("battery"), top_k=5, doc_ids=["b"])
    assert [h.chunk.doc_id for h in only_b] == ["b"]
    assert store.find_by_sha256("sb").id == "b"
    assert store.get_pages("a")[0].text.startswith("the drone")


def test_memory_store_search_and_filter():
    store, embedder = InMemoryStore(), HashEmbedder()
    _fill(store, embedder)
    _check_store(store, embedder)


@pytest.mark.postgres
@pytest.mark.skipif("DOCAGENT_TEST_DATABASE_URL" not in os.environ, reason="no test database configured")
def test_pgvector_store_matches_memory_store_behaviour():
    import psycopg

    from docagent.store.pgvector import EmbeddingMismatchError, PgVectorStore

    url = os.environ["DOCAGENT_TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as conn:  # start from an empty schema
        conn.execute("DROP TABLE IF EXISTS chunks, pages, documents, store_meta")
    embedder = HashEmbedder()
    store = PgVectorStore(url, embedder.name, embedder.dim)
    _fill(store, embedder)
    _check_store(store, embedder)
    with pytest.raises(EmbeddingMismatchError):
        PgVectorStore(url, "some-other-model", embedder.dim)
