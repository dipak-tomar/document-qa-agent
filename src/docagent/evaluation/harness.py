"""Evaluation harness: run the golden set through the real service and score it.

Everything here is deterministic string/set logic, no LLM-as-judge, so a score means exactly
what the code below says it means:

Retrieval (answerable questions only; the user's question, top_k chunks, before any agent step,
with the configured retrieval mode and the question's metadata filters, if any)
  hit@1, hit@k   is a chunk from an expected (document, page) ranked 1st / in the top k?
  MRR            mean of 1/rank of the first relevant chunk (0 if none in the top k)
  (evaluation/retrieval.py compares retrieval modes in more depth: recall@k, MRR, nDCG, latency)

Answers
  answer_accuracy   answerable questions where the agent answered AND every must_include
                    fact appears in the answer text (normalised: lowercase, no "$" or ",")
  fact_recall       mean fraction of must_include facts present
  citation_accuracy answerable questions whose citations include an expected page
  refusal_accuracy  unanswerable questions the agent correctly declined
  latency           wall-clock seconds per /ask, p50 and p95

Extraction
  field_accuracy    fraction of expected invoice fields extracted exactly
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from docagent.extraction.invoice import LLMInvoiceExtractor, RuleInvoiceExtractor, extract_invoice
from docagent.ingest.pdf import tesseract_available
from docagent.llm import DEFAULT_MODELS, OfflineChatModel
from docagent.models import SearchFilters
from docagent.service import DocAgentService

ROOT = Path(__file__).resolve().parents[3]
GOLDEN_DIR = ROOT / "eval" / "golden"
SAMPLES_DIR = ROOT / "data" / "samples"


def normalise(text: str) -> str:
    text = text.lower().replace("$", "").replace(",", "").replace("\u2212", "-")
    return re.sub(r"\s+", " ", text)


@dataclass
class QuestionResult:
    id: str
    tags: list[str]
    answerable_expected: bool
    answered: bool
    correct: bool
    fact_recall: float | None
    citation_correct: bool | None
    retrieval_rank: int | None  # 1-based rank of first relevant chunk; None if not in top k
    latency_s: float
    answer: str
    cited_pages: list[str]
    tool_calls: list[str]
    warnings: list[str] = field(default_factory=list)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_corpus(version: str) -> list[dict]:
    """The documents a golden version is measured on, with their metadata
    (eval/golden/<version>/documents.jsonl: filename, doc_type, doc_date)."""
    return load_jsonl(GOLDEN_DIR / version / "documents.jsonl")


def ingest_samples(svc: DocAgentService, corpus: list[dict] | None = None) -> dict[str, str]:
    """Ingest the given corpus (default: every sample PDF, no metadata); return filename -> doc_id."""
    if corpus is None:
        corpus = [{"filename": pdf.name} for pdf in sorted(SAMPLES_DIR.glob("*.pdf"))]
    ids = {}
    for item in corpus:
        data = (SAMPLES_DIR / item["filename"]).read_bytes()
        result = svc.ingest(
            data, item["filename"], doc_type=item.get("doc_type"), doc_date=item.get("doc_date")
        )
        ids[item["filename"]] = result.document.id
    return ids


def question_filters(q: dict) -> SearchFilters | None:
    return SearchFilters.model_validate(q["filters"]) if q.get("filters") else None


def evaluate_question(svc: DocAgentService, q: dict) -> QuestionResult:
    expected = {(q["doc"], p) for p in q["pages"]}
    filters = question_filters(q)

    rank = None
    hits = svc.search(q["question"], filters=filters, top_k=svc.settings.top_k).hits
    for i, hit in enumerate(hits, start=1):
        if (hit.chunk.filename, hit.chunk.page_no) in expected:
            rank = i
            break

    start = time.perf_counter()
    answer = svc.ask(q["question"], filters=filters)
    latency = time.perf_counter() - start

    cited = {(c.filename, c.page) for c in answer.citations}
    if q["answerable"]:
        text = normalise(answer.answer)
        found = [f for f in q["must_include"] if normalise(f) in text]
        fact_recall = len(found) / len(q["must_include"])
        correct = answer.answerable and fact_recall == 1.0
        citation_correct = bool(cited & expected)
    else:
        fact_recall, citation_correct = None, None
        correct = not answer.answerable
    return QuestionResult(
        id=q["id"],
        tags=q["tags"],
        answerable_expected=q["answerable"],
        answered=answer.answerable,
        correct=correct,
        fact_recall=fact_recall,
        citation_correct=citation_correct,
        retrieval_rank=rank if q["answerable"] else None,
        latency_s=round(latency, 3),
        answer=answer.answer,
        cited_pages=[f"{f} p{p}" for f, p in sorted(cited)],
        tool_calls=answer.tool_calls,
        warnings=answer.warnings,
    )


def evaluate_invoices(svc: DocAgentService, golden: list[dict], doc_ids: dict[str, str]) -> dict:
    offline = isinstance(svc.model, OfflineChatModel)
    extractor = RuleInvoiceExtractor() if offline else LLMInvoiceExtractor(svc.model)
    per_doc, correct, total = [], 0, 0
    for item in golden:
        try:
            inv = extract_invoice(svc.document_text(doc_ids[item["doc"]]), extractor).invoice
            got = inv.model_dump(mode="json")
            got["line_item_count"] = len(inv.line_items)
            error = None
        except Exception as exc:  # a failed extraction scores 0 on every field
            got, error = {}, f"{type(exc).__name__}: {exc}"[:300]
        fields = {}
        for name, want in item["expected"].items():
            have = got.get(name)
            ok = (normalise(str(have)) == normalise(str(want))) if have is not None else False
            if name in ("subtotal", "tax", "total") and have is not None:
                ok = abs(float(have) - float(want)) < 0.005  # 931 == 931.00
            fields[name] = {"expected": want, "got": have, "ok": ok}
            correct += ok
            total += 1
        per_doc.append({"doc": item["doc"], "fields": fields, "error": error})
    return {
        "method": extractor.method,
        "field_accuracy": round(correct / total, 3),
        "fields_total": total,
        "fields_correct": correct,
        "documents": per_doc,
    }


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarise(results: list[QuestionResult], top_k: int) -> dict:
    answerable = [r for r in results if r.answerable_expected]
    negatives = [r for r in results if not r.answerable_expected]
    latencies = sorted(r.latency_s for r in results)
    summary = {
        "questions": len(results),
        "retrieval": {
            "hit@1": _rate([r.retrieval_rank == 1 for r in answerable]),
            f"hit@{top_k}": _rate([r.retrieval_rank is not None for r in answerable]),
            "mrr": round(
                statistics.fmean(1 / r.retrieval_rank if r.retrieval_rank else 0 for r in answerable), 3
            ),
        },
        "answers": {
            "answer_accuracy": _rate([r.correct for r in answerable]),
            "fact_recall": round(statistics.fmean(r.fact_recall for r in answerable), 3),
            "citation_accuracy": _rate([bool(r.citation_correct) for r in answerable]),
            "refusal_accuracy": _rate([r.correct for r in negatives]),
        },
        "latency_s": {
            "p50": round(statistics.median(latencies), 3),
            "p95": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 3),
        },
        "by_tag": {},
    }
    for tag in sorted({t for r in results for t in r.tags}):
        tagged = [r for r in results if tag in r.tags]
        summary["by_tag"][tag] = {"n": len(tagged), "accuracy": _rate([r.correct for r in tagged])}
    return summary


def git_commit() -> str:
    if os.environ.get("GIT_COMMIT", "unknown") != "unknown":  # set when running inside Docker
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_eval(svc: DocAgentService, version: str = "v1") -> dict:
    golden = GOLDEN_DIR / version
    doc_ids = ingest_samples(svc, load_corpus(version))
    questions = load_jsonl(golden / "questions.jsonl")
    results = [evaluate_question(svc, q) for q in questions]
    s = svc.settings
    return {
        "meta": {
            "golden_version": version,
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "llm_provider": s.llm_provider,
            "llm_model": s.llm_model or DEFAULT_MODELS.get(s.llm_provider, "-"),
            "answerer": type(svc.answerer).__name__,
            "embedding": svc.embedder.name,
            "store": s.store,
            "retrieval_mode": s.retrieval_mode,
            "reranker": s.reranker,
            "query_rewrite": s.query_rewrite,
            "top_k": s.top_k,
            "tesseract_available": tesseract_available(),
        },
        "summary": summarise(results, s.top_k),
        "extraction": evaluate_invoices(svc, load_jsonl(golden / "invoices.jsonl"), doc_ids),
        "questions": [r.__dict__ for r in results],
    }


def to_markdown(report: dict) -> str:
    m, s, x = report["meta"], report["summary"], report["extraction"]
    k = m["top_k"]
    lines = [
        f"# Eval report: golden {m['golden_version']}",
        "",
        f"- run at: {m['run_at']} (commit `{m['git_commit']}`)",
        f"- LLM: `{m['llm_provider']}` / `{m['llm_model']}` (answerer: {m['answerer']})",
        f"- embeddings: `{m['embedding']}`, store: `{m['store']}`, top_k={k}",
        f"- retrieval: mode `{m.get('retrieval_mode', 'dense')}`, reranker `{m.get('reranker', 'none')}`, "
        f"query rewrite {m.get('query_rewrite', False)}",
        f"- tesseract available: {m['tesseract_available']}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| retrieval hit@1 | {s['retrieval']['hit@1']} |",
        f"| retrieval hit@{k} | {s['retrieval'][f'hit@{k}']} |",
        f"| retrieval MRR | {s['retrieval']['mrr']} |",
        f"| answer accuracy (answerable) | {s['answers']['answer_accuracy']} |",
        f"| fact recall | {s['answers']['fact_recall']} |",
        f"| citation accuracy | {s['answers']['citation_accuracy']} |",
        f"| refusal accuracy (unanswerable) | {s['answers']['refusal_accuracy']} |",
        f"| invoice field accuracy ({x['method']}) | {x['field_accuracy']} "
        f"({x['fields_correct']}/{x['fields_total']}) |",
        f"| latency p50 / p95 (s) | {s['latency_s']['p50']} / {s['latency_s']['p95']} |",
        "",
        "## By tag",
        "",
        "| tag | n | accuracy |",
        "|---|---|---|",
        *[f"| {t} | {v['n']} | {v['accuracy']} |" for t, v in s["by_tag"].items()],
        "",
        "## Per question",
        "",
        "| id | correct | retrieval rank | cited | answer |",
        "|---|---|---|---|---|",
    ]
    for q in report["questions"]:
        answer = q["answer"].replace("|", "\\|").replace("\n", " ")[:120]
        lines.append(
            f"| {q['id']} | {'yes' if q['correct'] else 'no'} | {q['retrieval_rank'] or '-'} "
            f"| {', '.join(q['cited_pages']) or '-'} | {answer} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    m = report["meta"]
    name = f"{m['golden_version']}__{m['llm_provider']}-{m['llm_model']}__{m['embedding']}"
    # non-default retrieval gets its own file instead of overwriting the default run's report
    if m.get("retrieval_mode", "dense") != "dense" or m.get("reranker", "none") != "none":
        name += f"__{m['retrieval_mode']}-rerank-{m['reranker']}"
    if m.get("query_rewrite"):
        name += "-rewrite"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / f"{slug}.json", out_dir / f"{slug}.md"
    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    md_path.write_text(to_markdown(report))
    return json_path, md_path
