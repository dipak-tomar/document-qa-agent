"""Retrieval evaluation: compare retrieval configurations on the golden set, no LLM involved.

Each configuration (for example "dense", "keyword", "hybrid", "hybrid+rerank") retrieves the
top DEPTH chunks for every answerable golden question, with the question's metadata filters if
it has any. A chunk is relevant if its (document, page) is one of the question's expected pages.
A question can expect several pages; several chunks of one page count once (the first one).

  recall@k   fraction of the expected pages that appear in the top k chunks, averaged
  MRR        mean of 1 / rank of the first relevant chunk (0 if none in the top DEPTH)
  nDCG@k     binary-gain nDCG: a relevant page's first chunk at rank r adds 1 / log2(r + 1);
             divided by the best possible value (all expected pages at the top)
  latency    wall-clock time of the whole retrieval call (query embedding, SQL, fusion,
             reranking) in milliseconds: each question is timed `latency_repeats` times (after
             the untimed quality pass, which warms up), configurations interleaved; the median
             per question, then p50 and p95 over the questions

Everything is deterministic set arithmetic on ranked lists; the numbers mean exactly this.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from docagent.evaluation.harness import (
    GOLDEN_DIR,
    git_commit,
    ingest_samples,
    load_corpus,
    load_jsonl,
    question_filters,
)
from docagent.service import DocAgentService

DEPTH = 10
RECALL_KS = (1, 3, 5)
NDCG_K = 5
DEFAULT_CONFIGS = ("dense", "keyword", "hybrid", "dense+rerank", "hybrid+rerank")


def parse_config(name: str) -> dict:
    """ "hybrid+rerank" -> mode hybrid, lexical reranker; "+rerank:llm" picks another reranker;
    "+rewrite" enables query rewriting."""
    mode, *flags = name.split("+")
    if mode not in ("dense", "keyword", "hybrid"):
        raise ValueError(f"unknown retrieval mode in config {name!r}")
    options: dict = {"mode": mode, "reranker": "none", "rewrite_query": False}
    for flag in flags:
        key, _, value = flag.partition(":")
        if key == "rerank":
            options["reranker"] = value or "lexical"
        elif key == "rewrite":
            options["rewrite_query"] = True
        else:
            raise ValueError(f"unknown flag {flag!r} in config {name!r}")
    return options


def first_relevant_rank(units: list[tuple[str, int]], relevant: set[tuple[str, int]]) -> int | None:
    return next((i for i, u in enumerate(units, start=1) if u in relevant), None)


def recall_at(units: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> float:
    return len(relevant & set(units[:k])) / len(relevant)


def ndcg_at(units: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> float:
    seen: set[tuple[str, int]] = set()
    dcg = 0.0
    for i, unit in enumerate(units[:k], start=1):
        if unit in relevant and unit not in seen:
            seen.add(unit)
            dcg += 1 / math.log2(i + 1)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def score_ranking(units: list[tuple[str, int]], relevant: set[tuple[str, int]]) -> dict:
    rank = first_relevant_rank(units, relevant)
    return {
        "first_relevant_rank": rank,
        **{f"recall@{k}": recall_at(units, relevant, k) for k in RECALL_KS},
        "mrr": 1 / rank if rank else 0.0,
        f"ndcg@{NDCG_K}": ndcg_at(units, relevant, NDCG_K),
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _mean(rows: list[dict], key: str) -> float:
    return round(statistics.fmean(r[key] for r in rows), 3)


def _summary(rows: list[dict]) -> dict:
    metrics = [f"recall@{k}" for k in RECALL_KS] + ["mrr", f"ndcg@{NDCG_K}"]
    return {"n": len(rows), **{m: _mean(rows, m) for m in metrics}}


def run_retrieval_eval(
    svc: DocAgentService,
    version: str = "v2",
    configs: tuple[str, ...] | list[str] = DEFAULT_CONFIGS,
    latency_repeats: int = 5,
) -> dict:
    corpus = load_corpus(version)
    ingest_samples(svc, corpus)
    questions = [q for q in load_jsonl(GOLDEN_DIR / version / "questions.jsonl") if q["answerable"]]
    if not questions:
        raise ValueError(f"golden set {version} has no answerable questions")

    options = {name: parse_config(name) for name in configs}

    def search(q: dict, name: str):
        return svc.search(q["question"], filters=question_filters(q), top_k=DEPTH, **options[name]).hits

    # 1) Quality: one pass per configuration. Retrieval is deterministic, so one pass is enough;
    #    it also warms up the embedding model, connections and database caches.
    results: dict[str, dict] = {}
    per_question: dict[str, dict] = {q["id"]: {"tags": q["tags"], "configs": {}} for q in questions}
    for name in configs:
        rows = []
        for q in questions:
            units = [(h.chunk.filename, h.chunk.page_no) for h in search(q, name)]
            row = {
                "id": q["id"],
                "tags": q["tags"],
                **score_ranking(units, {(q["doc"], p) for p in q["pages"]}),
            }
            rows.append(row)
            per_question[q["id"]]["configs"][name] = row["first_relevant_rank"]
        by_tag = {
            tag: _summary([r for r in rows if tag in r["tags"]])
            for tag in sorted({t for r in rows for t in r["tags"]})
        }
        results[name] = {"options": options[name], "summary": _summary(rows), "by_tag": by_tag}

    # 2) Latency: `latency_repeats` timed passes with the configurations interleaved per question,
    #    so background load on the machine hits every configuration alike. Per question, the
    #    median of its repeats; then p50 / p95 over the questions.
    timings: dict[str, dict[str, list[float]]] = {n: {q["id"]: [] for q in questions} for n in configs}
    for _ in range(latency_repeats):
        for q in questions:
            for name in configs:
                start = time.perf_counter()
                search(q, name)
                timings[name][q["id"]].append((time.perf_counter() - start) * 1000)
    for name in configs:
        per_query = [statistics.median(t) for t in timings[name].values()]
        results[name]["latency_ms"] = {
            "p50": round(statistics.median(per_query), 2),
            "p95": round(_percentile(per_query, 0.95), 2),
        }

    s = svc.settings
    docs = svc.list_documents()
    return {
        "meta": {
            "golden_version": version,
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "embedding": svc.embedder.name,
            "store": s.store,
            "keyword_backend": "postgres full-text (ts_rank)"
            if s.store == "pgvector"
            else "BM25 (in-memory)",
            "depth": DEPTH,
            "candidate_k": s.candidate_k,
            "rrf_k": s.rrf_k,
            "latency_repeats": latency_repeats,
            "documents": len(docs),
            "pages": sum(d.num_pages for d in docs),
            "questions": len(questions),
        },
        "configs": results,
        "questions": [{"id": qid, **v} for qid, v in per_question.items()],
    }


def to_markdown(report: dict) -> str:
    m, configs = report["meta"], report["configs"]
    names = list(configs)
    recall_cols = [f"recall@{k}" for k in RECALL_KS]
    lines = [
        f"# Retrieval eval: golden {m['golden_version']}",
        "",
        f"- run at: {m['run_at']} (commit `{m['git_commit']}`)",
        f"- embeddings: `{m['embedding']}`, store: `{m['store']}`, keyword search: {m['keyword_backend']}",
        f"- corpus: {m['documents']} documents, {m['pages']} pages; {m['questions']} answerable questions",
        f"- ranked list depth {m['depth']}; hybrid/rerank candidates per retriever: {m['candidate_k']}; "
        f"RRF k={m['rrf_k']}",
        f"- latency: median of {m['latency_repeats']} interleaved timed runs per question, then p50 / p95 "
        "over questions; wall clock on one machine, so indicative only",
        "- metric definitions: see `src/docagent/evaluation/retrieval.py`",
        "",
        "| config | " + " | ".join(recall_cols) + f" | MRR | nDCG@{NDCG_K} | latency p50 / p95 (ms) |",
        "|---|" + "---|" * (len(recall_cols) + 3),
    ]
    for name in names:
        c = configs[name]
        s, lat = c["summary"], c["latency_ms"]
        values = " | ".join(f"{s[col]:.3f}" for col in [*recall_cols, "mrr", f"ndcg@{NDCG_K}"])
        lines.append(f"| {name} | {values} | {lat['p50']} / {lat['p95']} |")
    tags = sorted({t for c in configs.values() for t in c["by_tag"]})
    lines += [
        "",
        "## MRR by tag",
        "",
        "| tag | n | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for tag in tags:
        n = next(c["by_tag"][tag]["n"] for c in configs.values() if tag in c["by_tag"])
        cells = " | ".join(f"{configs[name]['by_tag'][tag]['mrr']:.3f}" for name in names)
        lines.append(f"| {tag} | {n} | {cells} |")
    lines += [
        "",
        f"## Rank of the first relevant chunk, per question (- = not in the top {m['depth']})",
        "",
        "| id | tags | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for q in report["questions"]:
        cells = " | ".join(str(q["configs"].get(name) or "-") for name in names)
        lines.append(f"| {q['id']} | {', '.join(q['tags'])} | {cells} |")
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    m = report["meta"]
    slug = re.sub(
        r"[^A-Za-z0-9._-]+", "-", f"retrieval__{m['golden_version']}__{m['embedding']}__{m['store']}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / f"{slug}.json", out_dir / f"{slug}.md"
    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    md_path.write_text(to_markdown(report))
    return json_path, md_path
