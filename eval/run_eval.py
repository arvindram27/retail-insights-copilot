"""Command line entry point: python -m eval.run_eval."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from eval.harness import run_all
from eval.report import GATING, build_report, build_text, write_reports

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXIT_OK = 0
EXIT_THRESHOLD = 1
EXIT_ERROR = 2


def report_dir(value: str | None) -> Path:
    """Resolve the report directory against the project root, never the cwd."""
    path = Path(value) if value else Path("eval")
    return path if path.is_absolute() else PROJECT_ROOT / path


def thresholds_met(report: dict[str, object]) -> bool:
    total = report["total"]
    if total["passed"] != total["questions"]:
        return False
    for name in GATING:
        values = report["dimensions"][name]
        if values["applicable"] and values["passed"] != values["applicable"]:
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("LANGSMITH_TRACING", "false")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
    parser = argparse.ArgumentParser(prog="eval.run_eval")
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--golden", default=None)
    args = parser.parse_args(argv)

    golden = Path(args.golden) if args.golden else PROJECT_ROOT / "eval" / "golden.jsonl"
    try:
        scores = asyncio.run(
            run_all(
                golden,
                PROJECT_ROOT / "tests" / "fixtures",
                PROJECT_ROOT / "docs" / "methodology",
                faults=args.faults,
            )
        )
    except Exception as error:
        print(f"eval error: {error}")
        return EXIT_ERROR

    report = build_report(scores, mode="faults" if args.faults else "faithful")
    json_path, text_path = write_reports(report, report_dir(args.report_dir), faults=args.faults)
    print(build_text(report))
    print(f"report: {json_path}")
    print(f"summary: {text_path}")
    return EXIT_OK if thresholds_met(report) else EXIT_THRESHOLD


if __name__ == "__main__":
    raise SystemExit(main())
