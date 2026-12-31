"""Command-line interface: run, report, compare."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from model_bench.config import SuiteRef, load_config
from model_bench.report import compare_runs, write_report
from model_bench.runner import run_benchmark
from model_bench.scorers.registry import available_scorers
from model_bench.suites import load_suite, resolve_suite_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-bench",
        description="Run the same eval suites against local and frontier LLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run suites against configured models")
    run.add_argument("--config", "-c", default="configs/example.yaml")
    run.add_argument("--dry-run", action="store_true", help="Estimate tokens and cost; do not call providers")
    run.add_argument("--resume", type=Path, default=None, help="Resume an existing run directory")
    run.add_argument("--no-report", action="store_true")

    report = sub.add_parser("report", help="Write a Markdown report and charts for a run")
    report.add_argument("run_dir", type=Path)
    report.add_argument("--example", action="store_true", help="Label the report as example data")

    compare = sub.add_parser("compare", help="Compare two or more run directories")
    compare.add_argument("run_dirs", nargs="+", type=Path)
    compare.add_argument("--out", type=Path, default=None)

    suites = sub.add_parser("suites", help="List suite items")
    suites.add_argument("--dir", default="suites")
    suites.add_argument("suite_id", nargs="?")

    scorers = sub.add_parser("scorers", help="List built-in scorers")
    scorers.set_defaults(command="scorers")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        config = load_config(args.config)
        out = asyncio.run(run_benchmark(config, dry_run=args.dry_run, resume_dir=args.resume))
        if args.dry_run:
            return 0
        print(f"Wrote results to {out}")
        if not args.no_report:
            report_path = write_report(out, example=_is_example_config(config))
            print(f"Wrote report to {report_path}")
        return 0
    if args.command == "report":
        path = write_report(args.run_dir, example=args.example)
        print(path.read_text(encoding="utf-8"))
        return 0
    if args.command == "compare":
        markdown = compare_runs(args.run_dirs, out_path=args.out)
        print(markdown)
        return 0
    if args.command == "suites":
        suites_dir = Path(args.dir)
        if args.suite_id:
            suite = load_suite(resolve_suite_path(SuiteRef(id=args.suite_id), suites_dir))
            print(f"{suite.id} v{suite.version} ({len(suite.items)} items)")
            for item in suite.items:
                print(f"  {item.id}\t{item.category or ''}\t{item.scorer or suite.defaults.get('scorer')}")
        else:
            for path in sorted(suites_dir.glob("*")):
                if path.suffix in {".yaml", ".yml", ".json"}:
                    suite = load_suite(path)
                    print(f"{suite.id}\t{len(suite.items)} items\t{suite.description[:80]}")
        return 0
    if args.command == "scorers":
        for name in available_scorers():
            print(name)
        return 0
    parser.error("unknown command")
    return 2


def _is_example_config(config) -> bool:
    return all(model.provider == "mock" for model in config.models)


if __name__ == "__main__":
    sys.exit(main())
