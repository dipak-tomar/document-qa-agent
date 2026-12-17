import pytest
from fastapi.testclient import TestClient

from docagent.api.main import app


@pytest.fixture
def client(service):
    app.state.service = service
    with TestClient(app) as c:
        yield c
    del app.state.service


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_provider"] == "offline" and body["documents"] == 3


def test_upload_list_ask_roundtrip(client, sample_bytes):
    files = {"file": ("scan.pdf", sample_bytes("invoice_INV-2042_scanned.pdf"), "application/pdf")}
    created = client.post("/documents", files=files)
    assert created.status_code == 201
    assert created.json()["document"]["num_pages"] == 1
    assert len(client.get("/documents").json()) == 4

    answer = client.post(
        "/ask", json={"question": "What is the maximum flight time of the Kestrel K2?"}
    ).json()
    assert answer["answerable"] and "41 minutes" in answer["answer"]
    assert answer["citations"][0]["page"] == 1


def test_rejects_non_pdf(client):
    r = client.post("/documents", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "doc_ids": ["nope"]}).status_code == 404


def test_invoice_extraction_endpoint(client):
    doc = next(d for d in client.get("/documents").json() if d["filename"] == "invoice_INV-2041.pdf")
    body = client.post(f"/documents/{doc['id']}/invoice").json()
    assert body["method"] == "rules" and body["invoice"]["total"] == "2616.30"
    assert client.post("/documents/missing/invoice").status_code == 404


def test_brief_needs_an_llm(client):
    doc = client.get("/documents").json()[0]
    r = client.post(f"/documents/{doc['id']}/brief")
    assert r.status_code == 503 and "needs an LLM" in r.json()["detail"]


def test_api_key_is_enforced_when_configured(service):
    from pydantic import SecretStr

    service.settings = service.settings.model_copy(update={"api_key": SecretStr("s3cret")})
    app.state.service = service
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200  # health stays open for load balancers
        assert c.get("/documents").status_code == 401
        assert c.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/documents", headers={"X-API-Key": "s3cret"}).status_code == 200
    del app.state.service


def test_empty_api_key_setting_disables_auth_instead_of_accepting_empty_key():
    from tests.conftest import offline_settings

    assert offline_settings(api_key="").api_key is None
    assert offline_settings(api_key="  ").api_key is None


def test_upload_with_metadata_and_filtered_search(client, sample_bytes):
    files = {"file": ("invoice_INV-2043.pdf", sample_bytes("invoice_INV-2043.pdf"), "application/pdf")}
    created = client.post("/documents", files=files, data={"doc_type": "invoice", "doc_date": "2026-06-18"})
    assert created.status_code == 201
    doc = created.json()["document"]
    assert doc["doc_type"] == "invoice" and doc["doc_date"] == "2026-06-18"
    bad_date = client.post("/documents", files=files, data={"doc_date": "18/06/2026"})
    assert bad_date.status_code == 422

    body = {"query": "total due", "filters": {"doc_types": ["invoice"], "date_from": "2026-06-01"}}
    for mode in ("dense", "keyword", "hybrid"):
        r = client.post("/search", json={**body, "retrieval_mode": mode, "reranker": "lexical", "top_k": 3})
        assert r.status_code == 200, r.text
        hits = r.json()["hits"]
        assert hits and {h["filename"] for h in hits} == {"invoice_INV-2043.pdf"}
        assert r.json()["queries"] == ["total due"]


def test_ask_accepts_retrieval_options(client):
    r = client.post(
        "/ask",
        json={
            "question": "What is the maximum flight time of the Kestrel K2?",
            "retrieval_mode": "hybrid",
            "reranker": "lexical",
            "filters": {"doc_ids": None, "doc_types": None},
        },
    )
    assert r.status_code == 200 and "41 minutes" in r.json()["answer"]


def test_retrieval_option_errors(client):
    # an LLM reranker without an LLM is a client error, not a 500
    r = client.post("/search", json={"query": "leave", "reranker": "llm"})
    assert r.status_code == 400 and "needs an LLM" in r.json()["detail"]
    assert client.post("/ask", json={"question": "leave?", "rewrite_query": True}).status_code == 400
    assert client.post("/search", json={"query": "leave", "retrieval_mode": "sparse"}).status_code == 422
    bad_range = {"query": "leave", "filters": {"date_from": "2026-05-01", "date_to": "2026-04-01"}}
    assert client.post("/search", json=bad_range).status_code == 422
    assert client.post("/search", json={"query": "x", "filters": {"doc_ids": ["nope"]}}).status_code == 404
