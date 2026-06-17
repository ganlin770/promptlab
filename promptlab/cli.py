"""promptlab CLI.

  promptlab run suites/starter.yaml --html report/report.html --jsonl report/results.jsonl
  promptlab run suites/starter.yaml --min-pass-rate 0.8        # CI gate (nonzero exit on fail)
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_suite
from .metrics import summarize
from .report import print_terminal, write_html
from .runner import run_suite


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    if args.provider:  # override every target's provider (e.g. force mock for offline runs)
        for t in suite.targets:
            t.provider = args.provider
    records = run_suite(suite, cache_dir=args.cache_dir, out_jsonl=args.jsonl)
    summary = summarize(records)
    print_terminal(summary)
    if args.html:
        write_html(summary, args.html, suite_name=suite.name)
        print(f"\nHTML report -> {args.html}")
    print(f"JSONL audit log -> {args.jsonl}")

    if args.min_pass_rate is not None:
        worst = min((m["pass_rate"] for m in summary["targets"].values()), default=0.0)
        gate = args.min_pass_rate * 100
        if worst < gate:
            print(f"\n[CI GATE] FAIL: lowest target pass rate {worst:.1f}% < {gate:.1f}%", file=sys.stderr)
            return 1
        print(f"\n[CI GATE] PASS: all targets >= {gate:.1f}% (lowest {worst:.1f}%)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="promptlab", description="hybrid rule + LLM-as-judge eval harness")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an eval suite")
    r.add_argument("suite", help="path to a YAML suite")
    r.add_argument("--provider", default=None, help="override all targets' provider (mock|anthropic|openai)")
    r.add_argument("--html", default="report/report.html", help="HTML report output path ('' to skip)")
    r.add_argument("--jsonl", default="report/results.jsonl", help="JSONL audit log path")
    r.add_argument("--cache-dir", default=".promptlab_cache", help="response cache dir")
    r.add_argument("--min-pass-rate", type=float, default=None, help="CI gate: fail if any target below this (0-1)")
    r.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    if not args.html:
        args.html = None
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
