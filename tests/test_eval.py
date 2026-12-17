import pytest

from docagent.evaluation.harness import normalise, run_eval, to_markdown
from docagent.service import DocAgentService


def test_normalise_ignores_currency_formatting():
    assert normalise("Total: $2,616.30") == "total: 2616.30"


def test_eval_runs_end_to_end_offline(settings):
    report = run_eval(DocAgentService(settings), "v1")
    s = report["summary"]
    assert s["questions"] == 23
    for value in (
        s["retrieval"]["hit@1"],
        s["answers"]["answer_accuracy"],
        report["extraction"]["field_accuracy"],
    ):
        assert 0.0 <= value <= 1.0
    assert "| retrieval MRR |" in to_markdown(report)


def test_eval_runs_on_golden_v2_with_filters(settings):
    report = run_eval(DocAgentService(settings), "v2")
    assert report["summary"]["questions"] == 45
    assert report["extraction"]["fields_total"] == 24
    filtered = [q for q in report["questions"] if "filtered" in q["tags"]]
    assert len(filtered) == 3
    # a filtered question can only cite the documents its filter allows
    flt_01 = next(q for q in filtered if q["id"] == "flt-01")
    assert all(p.startswith("invoice_INV-2043.pdf") for p in flt_01["cited_pages"])


# --- retrieval metrics -----------------------------------------------------------------------

A1, A2, B1 = ("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)


def test_recall_mrr_and_ndcg_by_hand():
    import math

    from docagent.evaluation.retrieval import score_ranking

    # two relevant pages; ranked list: irrelevant, A1, A1 again (counts once), A2
    s = score_ranking([B1, A1, A1, A2], {A1, A2})
    assert s["first_relevant_rank"] == 2
    assert s["recall@1"] == 0 and s["recall@3"] == 0.5 and s["recall@5"] == 1.0
    assert s["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert math.isclose(s["ndcg@5"], (1 / math.log2(3) + 1 / math.log2(5)) / ideal)

    perfect = score_ranking([A1, B1], {A1})
    assert perfect["mrr"] == 1.0 and perfect["ndcg@5"] == 1.0
    miss = score_ranking([B1], {A1})
    assert miss["first_relevant_rank"] is None and miss["mrr"] == 0 and miss["ndcg@5"] == 0


def test_parse_config():
    from docagent.evaluation.retrieval import parse_config

    assert parse_config("hybrid+rerank") == {"mode": "hybrid", "reranker": "lexical", "rewrite_query": False}
    assert parse_config("dense+rerank:llm+rewrite") == {
        "mode": "dense",
        "reranker": "llm",
        "rewrite_query": True,
    }
    with pytest.raises(ValueError):
        parse_config("sparse")
    with pytest.raises(ValueError):
        parse_config("dense+boost")


def test_retrieval_eval_runs_end_to_end_offline(settings, tmp_path):
    from docagent.evaluation.retrieval import run_retrieval_eval, write_report

    report = run_retrieval_eval(
        DocAgentService(settings), "v2", ["dense", "keyword", "hybrid+rerank"], latency_repeats=2
    )
    assert report["meta"]["questions"] == 40 and report["meta"]["documents"] == 7
    for config in report["configs"].values():
        s = config["summary"]
        assert s["n"] == 40
        assert 0 <= s["recall@1"] <= s["recall@3"] <= s["recall@5"] <= 1
        assert 0 <= s["mrr"] <= 1 and 0 <= s["ndcg@5"] <= 1
        assert config["latency_ms"]["p50"] <= config["latency_ms"]["p95"]
    json_path, md_path = write_report(report, tmp_path)
    assert "| hybrid+rerank |" in md_path.read_text() and json_path.exists()


def test_ingesting_the_corpus_twice_keeps_metadata_usable(settings):
    # golden metadata comes from JSON as strings; a second ingest of the same files must not
    # store "2026-06-18" as a string where filters compare dates
    from docagent.evaluation.harness import ingest_samples, load_corpus
    from docagent.models import SearchFilters

    svc = DocAgentService(settings)
    ingest_samples(svc, load_corpus("v2"))
    ingest_samples(svc, load_corpus("v2"))
    june = SearchFilters(doc_types=["invoice"], date_from="2026-06-01", date_to="2026-06-30")
    hits = svc.search("total due", filters=june).hits
    assert hits and {h.chunk.filename for h in hits} == {"invoice_INV-2043.pdf"}
