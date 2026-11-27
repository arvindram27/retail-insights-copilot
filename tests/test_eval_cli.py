"""CLI tests: exit codes, report files and stability."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from eval.run_eval import main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["LANGSMITH_TRACING"] = "false"
    env["LANGCHAIN_TRACING_V2"] = "false"
    return subprocess.run(
        [sys.executable, "-m", "eval.run_eval", *args],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_faithful_run_exits_zero(tmp_path: Path) -> None:
    code = main(["--report-dir", str(tmp_path)])

    assert code == 0
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.txt").exists()
    assert "informational on fake embeddings" in (tmp_path / "report.txt").read_text(
        encoding="utf-8"
    )


def test_faults_run_exits_one(tmp_path: Path) -> None:
    code = main(["--faults", "--report-dir", str(tmp_path)])

    assert code == 1
    assert (tmp_path / "report.faults.json").exists()
    assert (tmp_path / "report.faults.txt").exists()


def test_fault_report_lists_eight_failures(tmp_path: Path) -> None:
    main(["--faults", "--report-dir", str(tmp_path)])
    report = json.loads((tmp_path / "report.faults.json").read_text(encoding="utf-8"))

    assert len(report["failures"]) == 8


def test_two_faithful_runs_are_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    main(["--report-dir", str(first)])
    main(["--report-dir", str(second)])

    assert (first / "report.json").read_bytes() == (second / "report.json").read_bytes()


def test_module_entry_point_faithful(tmp_path: Path) -> None:
    result = _run("--report-dir", str(tmp_path))

    assert result.returncode == 0
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.txt").exists()
    assert "informational on fake embeddings" in (tmp_path / "report.txt").read_text(
        encoding="utf-8"
    )


def test_module_entry_point_faults(tmp_path: Path) -> None:
    result = _run("--faults", "--report-dir", str(tmp_path))

    assert result.returncode == 1
    assert (tmp_path / "report.faults.json").exists()
    assert (tmp_path / "report.faults.txt").exists()
