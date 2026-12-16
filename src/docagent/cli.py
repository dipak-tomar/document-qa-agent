"""Command line: `docagent ingest|ask|eval`. Uses the same DocAgentService as the API.

Note: with the default in-memory store nothing persists between commands, so `ask` ingests the
sample documents first unless DOCAGENT_STORE=pgvector.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docagent.config import get_settings
from docagent.service import DocAgentService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docagent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="ingest PDF files")
    p_ingest.add_argument("paths", nargs="+", type=Path)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")

    p_eval = sub.add_parser("eval", help="run the golden-set evaluation")
    p_eval.add_argument("--golden", default="v1", help="golden set version (directory in eval/golden)")
    p_eval.add_argument("--out", type=Path, default=Path("eval/reports"))

    args = parser.parse_args(argv)
    svc = DocAgentService(get_settings())

    if args.command == "ingest":
        for path in args.paths:
            result = svc.ingest(path.read_bytes(), path.name)
            print(result.model_dump_json())
    elif args.command == "ask":
        if svc.settings.store == "memory":
            from docagent.evaluation.harness import ingest_samples

            ingest_samples(svc)
        print(svc.ask(args.question).model_dump_json(indent=2))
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
