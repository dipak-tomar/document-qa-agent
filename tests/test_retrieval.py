"""Hybrid retrieval, fusion, reranking and query rewriting. No network: LLM steps use fakes."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage

from docagent.models import Chunk, SearchFilters, SearchHit
from docagent.retrieval.fusion import reciprocal_rank_fusion
from docagent.retrieval.rerank import LexicalReranker, LLMReranker
from docagent.retrieval.retriever import RetrievalOptions, Retriever
from docagent.retrieval.rewrite import LLMQueryRewriter
from docagent.retrieval.text import terms
from docagent.service import DocAgentService, RetrievalUnavailable
from tests.conftest import offline_settings
from tests.fakes import ScriptedChatModel


def hit(cid: str, text: str = "", score: float = 0.0) -> SearchHit:
    chunk = Chunk(
        id=cid, doc_id=cid.split(":")[0], filename=f"{cid}.pdf", page_no=1, chunk_index=0, text=text
    )
    return SearchHit(chunk=chunk, score=score)


def structured(name: str, args: dict) -> AIMessage:
    """What a tool-calling model returns for with_structured_output(<schema named `name`>)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "s1"}])


# --- text ------------------------------------------------------------------------------------


def test_terms_keep_identifiers_and_their_parts():
    assert terms("Error VPN-417, total $5,108.40 (v4.2.1)") == [
        "error",
        "vpn-417",
        "vpn",
        "417",
        "total",
        "5108.40",
        "v4.2.1",
        "v4",
        "2",
        "1",
    ]
    assert terms("What are the days?") == ["day"]


# --- fusion ----------------------------------------------------------------------------------


def test_rrf_scores_and_order():
    dense = [hit("a"), hit("b"), hit("c")]
    keyword = [hit("c"), hit("d")]
    fused = reciprocal_rank_fusion([dense, keyword], k=60)
    scores = {h.chunk.id: h.score for h in fused}
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)  # found by both
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    # b (rank 2 in dense) and d (rank 2 in keyword) tie on score; the tie-break is the chunk id
    assert [h.chunk.id for h in fused] == ["c", "a", "b", "d"]


def test_rrf_ignores_duplicates_within_one_list_and_handles_empty_lists():
    fused = reciprocal_rank_fusion([[hit("a"), hit("a"), hit("b")], []], k=0)
    assert [(h.chunk.id, h.score) for h in fused] == [("a", 1.0), ("b", pytest.approx(1 / 3))]
    assert reciprocal_rank_fusion([[], []]) == []


# --- rerankers -------------------------------------------------------------------------------


def test_lexical_reranker_promotes_the_passage_that_covers_the_query():
    hits = [
        hit("x:1", "Laptops are refreshed every 36 months."),
        hit("x:2", "Error VPN-417 means the device certificate has expired."),
        hit("x:3", "The VPN client is Tunnelbird."),
    ]
    out = LexicalReranker().rerank("what does error VPN-417 mean", hits)
    assert [h.chunk.id for h in out][0] == "x:2"
    assert out[0].score > out[1].score
    assert LexicalReranker().rerank("anything", []) == []


def test_lexical_reranker_keeps_retrieval_order_when_nothing_matches():
    hits = [hit("x:1", "alpha"), hit("x:2", "beta"), hit("x:3", "gamma")]
    out = LexicalReranker().rerank("completely unrelated words", hits)
    assert [h.chunk.id for h in out] == ["x:1", "x:2", "x:3"]


def test_llm_reranker_follows_the_model_and_keeps_omitted_passages():
    hits = [hit("x:1", "one"), hit("x:2", "two"), hit("x:3", "three")]
    model = ScriptedChatModel(responses=[structured("PassageRanking", {"ranking": ["P3", "p1", "P9", "P3"]})])
    out = LLMReranker(model).rerank("question", hits)
    # P3 then P1 as ranked; P9 does not exist; P2 (left out by the model) keeps its place after them
    assert [h.chunk.id for h in out] == ["x:3", "x:1", "x:2"]
    assert model.calls == 1


def test_llm_reranker_falls_back_to_retrieval_order_on_bad_output():
    hits = [hit("x:1", "one"), hit("x:2", "two")]
    model = ScriptedChatModel(responses=[AIMessage(content="I refuse to use tools")])
    assert [h.chunk.id for h in LLMReranker(model).rerank("q", hits)] == ["x:1", "x:2"]


# --- query rewriting -------------------------------------------------------------------------


def test_query_rewriter_returns_the_model_query():
    model = ScriptedChatModel(
        responses=[structured("RewrittenQuery", {"query": "  annual leave  carry over "})]
    )
    assert LLMQueryRewriter(model).rewrite("how many vacation days roll over?") == "annual leave carry over"


def test_query_rewriter_returns_none_for_no_change_or_failure():
    same = ScriptedChatModel(responses=[structured("RewrittenQuery", {"query": "Leave policy"})])
    assert LLMQueryRewriter(same).rewrite("leave policy") is None
    broken = ScriptedChatModel(responses=[AIMessage(content="no tool call")])
    assert LLMQueryRewriter(broken).rewrite("leave policy") is None


# --- the retriever over the real sample documents ------------------------------------------------


QUESTION = "How many days of annual leave do full-time employees receive?"


def test_dense_mode_is_the_plain_vector_search(service):
    options = RetrievalOptions(mode="dense", top_k=5)
    result = Retriever(service.store, service.embedder).retrieve(QUESTION, options)
    direct = service.store.dense_search(service.embedder.embed_query(QUESTION), 5)
    assert [(h.chunk.id, h.score) for h in result.hits] == [(h.chunk.id, h.score) for h in direct]
    assert result.queries == [QUESTION]


@pytest.mark.parametrize("mode", ["dense", "keyword", "hybrid"])
def test_every_mode_finds_the_annual_leave_page(service, mode):
    hits = service.search(QUESTION, mode=mode).hits
    assert (hits[0].chunk.filename, hits[0].chunk.page_no) == ("halden_employee_handbook.pdf", 2)
    assert len(hits) <= service.settings.top_k


def test_keyword_mode_finds_exact_identifiers(service):
    hits = service.search("invoice INV-2041", mode="keyword").hits
    assert hits[0].chunk.filename == "invoice_INV-2041.pdf"


def test_hybrid_fuses_dense_and_keyword(service):
    dense = [h.chunk.id for h in service.search(QUESTION, mode="dense", top_k=20).hits]
    keyword = [h.chunk.id for h in service.search(QUESTION, mode="keyword", top_k=20).hits]
    hybrid = service.search(QUESTION, mode="hybrid", top_k=20).hits
    assert {h.chunk.id for h in hybrid} == set(dense) | set(keyword)
    assert all(a.score >= b.score for a, b in zip(hybrid, hybrid[1:], strict=False))


def test_filters_restrict_every_mode(service):
    k2 = next(d for d in service.list_documents() if d.filename.startswith("kestrel"))
    for mode in ("dense", "keyword", "hybrid"):
        hits = service.search("battery leave invoice", mode=mode, filters=SearchFilters(doc_ids=[k2.id])).hits
        assert hits and {h.chunk.doc_id for h in hits} == {k2.id}


def test_rerank_and_rewrite_run_in_the_pipeline(service):
    model = ScriptedChatModel(
        responses=[
            structured("RewrittenQuery", {"query": "annual leave days per calendar year"}),
            structured("PassageRanking", {"ranking": ["P2", "P1"]}),
        ]
    )
    svc = DocAgentService(
        offline_settings(retrieval_mode="hybrid", reranker="llm", query_rewrite=True),
        store=service.store,
        embedder=service.embedder,
        model=model,
        answerer=service.answerer,
    )
    result = svc.search(QUESTION)
    assert result.queries == [QUESTION, "annual leave days per calendar year"]
    assert model.calls == 2  # one rewrite, one rerank
    assert len(result.hits) == svc.settings.top_k


def test_llm_steps_need_an_llm(service):
    with pytest.raises(RetrievalUnavailable):
        service.search(QUESTION, reranker="llm")
    with pytest.raises(RetrievalUnavailable):
        service.search(QUESTION, rewrite_query=True)
    with pytest.raises(RetrievalUnavailable):  # caught at start-up, not on the first request
        DocAgentService(offline_settings(reranker="llm"))


def test_ask_uses_the_requested_mode_and_filters(service, sample_bytes):
    service.ingest(sample_bytes("invoice_INV-2043.pdf"), "invoice_INV-2043.pdf", doc_type="invoice")
    service.ingest(sample_bytes("invoice_INV-2041.pdf"), "invoice_INV-2041.pdf", doc_date=date(2026, 3, 14))
    june = SearchFilters(doc_types=["invoice"], date_from=date(2026, 6, 1))
    assert service.search("total due", filters=june).hits == []  # INV-2043 has no date yet
    service.ingest(
        sample_bytes("invoice_INV-2043.pdf"),
        "invoice_INV-2043.pdf",
        doc_type="invoice",
        doc_date=date(2026, 6, 18),
    )
    answer = service.ask("What is the total due?", filters=june, mode="hybrid", reranker="lexical")
    assert answer.answerable and "5,108.40" in answer.answer
    assert {c.filename for c in answer.citations} == {"invoice_INV-2043.pdf"}
