"""Report tests: determinism, content and structure."""

from __future__ import annotations

import json
import re

from eval.report import DIMENSIONS, build_report, build_text
from eval.scoring import QuestionScore


def _score(item_id: str, *, passed: bool = True, holdout: bool = False) -> QuestionScore:
    return QuestionScore(
        id=item_id,
        holdout=holdout,
        expected_path="data",
        actual_path="data",
        expected_status="answered",
        actual_status="answered",
        checks={"path": True, "sql": True},
        passed=passed,
        failure=None if passed else "sql",
    )


def test_totals() -> None:
    report = build_report([_score("q01"), _score("q02", passed=False)], mode="faithful")

    assert report["total"]["passed"] == 1
    assert report["total"]["questions"] == 2


def test_dev_and_holdout_are_split() -> None:
    report = build_report([_score("q01"), _score("q05", holdout=True)], mode="faithful")

    assert report["dev"]["questions"] == 1
    assert report["holdout"]["questions"] == 1


def test_json_is_deterministic() -> None:
    scores = [_score("q01"), _score("q02", passed=False)]
    first = json.dumps(build_report(scores, mode="faithful"), sort_keys=True, indent=2)
    second = json.dumps(build_report(scores, mode="faithful"), sort_keys=True, indent=2)

    assert first == second


def test_no_timestamps_in_report() -> None:
    text = json.dumps(build_report([_score("q01")], mode="faithful"), sort_keys=True)

    assert not re.search(r"\d{4}-\d{2}-\d{2}", text)
    assert "timestamp" not in text
    assert "uuid" not in text


def test_text_lists_every_dimension() -> None:
    report = build_report([_score("q01")], mode="faithful")
    text = build_text(report)

    for name in DIMENSIONS:
        assert name in text


def test_doc_is_labelled_informational() -> None:
    report = build_report([_score("q01")], mode="faithful")

    assert report["doc"]["note"].startswith("informational on fake embeddings")
    assert "informational on fake embeddings" in build_text(report)


def test_failure_entries_carry_fields() -> None:
    report = build_report([_score("q02", passed=False)], mode="faithful")
    failure = report["failures"][0]

    assert {"id", "failure", "expected_path", "actual_path"} <= set(failure)
