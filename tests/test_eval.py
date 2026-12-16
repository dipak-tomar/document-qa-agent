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
