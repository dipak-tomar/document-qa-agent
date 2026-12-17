"""Command line: `docagent ingest|ask|search|eval|eval-retrieval`. Uses the same DocAgentService as the API.

Note: with the default in-memory store nothing persists between commands, so `ask` ingests the
sample documents first unless DOCAGENT_STORE=pgvector.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from docagent.config import get_settings
from docagent.service import DocAgentService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docagent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="ingest PDF files")
    p_ingest.add_argument("paths", nargs="+", type=Path)
    p_ingest.add_argument("--doc-type", help="metadata for retrieval filters, e.g. invoice")
    p_ingest.add_argument("--doc-date", type=date.fromisoformat, help="metadata, YYYY-MM-DD")

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    _retrieval_args(p_ask)

    p_search = sub.add_parser("search", help="retrieve passages only (no answer)")
    p_search.add_argument("query")
    _retrieval_args(p_search)

    p_eval = sub.add_parser("eval", help="run the golden-set evaluation")
    p_eval.add_argument("--golden", default="v1", help="golden set version (directory in eval/golden)")
    p_eval.add_argument("--out", type=Path, default=Path("eval/reports"))

    p_reval = sub.add_parser("eval-retrieval", help="compare retrieval configurations on the golden set")
    p_reval.add_argument("--golden", default="v2")
    p_reval.add_argument(
        "--configs",
        default="dense,keyword,hybrid,dense+rerank,hybrid+rerank",
        help="comma-separated: <dense|keyword|hybrid>[+rerank[:lexical|llm]][+rewrite]",
    )
    p_reval.add_argument("--out", type=Path, default=Path("eval/reports"))

    args = parser.parse_args(argv)
    svc = DocAgentService(get_settings())

    if args.command == "ingest":
        for path in args.paths:
            result = svc.ingest(path.read_bytes(), path.name, doc_type=args.doc_type, doc_date=args.doc_date)
            print(result.model_dump_json())
    elif args.command in ("ask", "search"):
        if svc.settings.store == "memory":
            from docagent.evaluation.harness import ingest_samples, load_corpus

            ingest_samples(svc, load_corpus("v2"))  # with the v2 metadata, so filters work
        options = {"mode": args.mode, "reranker": args.reranker, "rewrite_query": args.rewrite or None}
        if args.command == "ask":
            print(svc.ask(args.question, **options).model_dump_json(indent=2))
        else:
            print(svc.search(args.query, **options).model_dump_json(indent=2))
    elif args.command == "eval":
        from docagent.evaluation.harness import run_eval, write_report

        report = run_eval(svc, args.golden)
        json_path, md_path = write_report(report, args.out)
        print(
            json.dumps(
                {
                    "summary": report["summary"],
                    "extraction_field_accuracy": report["extraction"]["field_accuracy"],
                },
                indent=2,
            )
        )
        print(f"wrote {json_path} and {md_path}", file=sys.stderr)
    elif args.command == "eval-retrieval":
        from docagent.evaluation.retrieval import run_retrieval_eval, write_report

        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        report = run_retrieval_eval(svc, args.golden, configs)
        json_path, md_path = write_report(report, args.out)
        summary = {
            name: {**c["summary"], "latency_ms": c["latency_ms"]} for name, c in report["configs"].items()
        }
        print(json.dumps(summary, indent=2))
        print(f"wrote {json_path} and {md_path}", file=sys.stderr)
    return 0


def _retrieval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=["dense", "keyword", "hybrid"], help="default: config")
    parser.add_argument("--reranker", choices=["none", "lexical", "llm"], help="default: config")
    parser.add_argument("--rewrite", action="store_true", help="rewrite the query with the LLM first")


if __name__ == "__main__":
    raise SystemExit(main())
