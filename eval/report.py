"""Build the deterministic evaluation report."""

from __future__ import annotations

import json
from pathlib import Path

from eval.scoring import QuestionScore

DIMENSIONS = ("path", "status", "answer", "sql", "doc", "refusal", "grounding", "citation")
GATING = ("path", "status", "answer", "sql", "refusal", "grounding", "citation")
DOC_NOTE = (
    "informational on fake embeddings: chance level, not a quality score; measured for real at P8b"
)
HONESTY_NOTE = (
    "The fake provider is scripted, so a perfect faithful score proves the harness "
    "and the scorer, not answer quality. Real numbers come at P8b."
)


def _dimensions(scores: list[QuestionScore]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for name in DIMENSIONS:
        applicable = [item.checks.get(name) for item in scores if item.checks.get(name) is not None]
        summary[name] = {
            "passed": sum(1 for value in applicable if value),
            "applicable": len(applicable),
        }
    return summary


def _block(scores: list[QuestionScore]) -> dict[str, object]:
    return {
        "passed": sum(1 for item in scores if item.passed),
        "questions": len(scores),
        "dimensions": _dimensions(scores),
    }


def build_report(scores: list[QuestionScore], *, mode: str) -> dict[str, object]:
    dev = [item for item in scores if not item.holdout]
    holdout = [item for item in scores if item.holdout]
    doc = _dimensions(scores)["doc"]
    return {
        "mode": mode,
        "note": HONESTY_NOTE,
        "total": _block(scores),
        "dev": _block(dev),
        "holdout": _block(holdout),
        "dimensions": _dimensions(scores),
        "doc": {
            **doc,
            "missed": sorted(item.id for item in scores if item.checks.get("doc") is False),
            "note": DOC_NOTE,
        },
        "failures": [
            {
                "id": item.id,
                "failure": item.failure,
                "expected_path": item.expected_path,
                "actual_path": item.actual_path,
                "expected_status": item.expected_status,
                "actual_status": item.actual_status,
            }
            for item in scores
            if not item.passed
        ],
        "questions": [item.model_dump() for item in scores],
    }


def build_text(report: dict[str, object]) -> str:
    lines = [
        f"mode: {report['mode']}",
        f"note: {HONESTY_NOTE}",
        (f"total: {report['total']['passed']}/{report['total']['questions']} passed"),
        (
            f"dev: {report['dev']['passed']}/{report['dev']['questions']}  "
            f"holdout: {report['holdout']['passed']}/{report['holdout']['questions']}"
        ),
    ]
    dimensions = report["dimensions"]
    for name in GATING:
        values = dimensions[name]
        lines.append(f"  {name}: {values['passed']}/{values['applicable']}")
    doc = report["doc"]
    lines.append(f"  doc: {doc['passed']}/{doc['applicable']} — {doc['note']}")
    if doc["missed"]:
        lines.append(f"    doc missed: {', '.join(doc['missed'])}")
    failures = report["failures"]
    if failures:
        lines.append("failures:")
        for item in failures:
            lines.append(f"  {item['id']}: {item['failure']}")
    return "\n".join(lines)


def write_reports(
    report: dict[str, object],
    directory: Path,
    *,
    faults: bool,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stem = "report.faults" if faults else "report"
    json_path = directory / f"{stem}.json"
    text_path = directory / f"{stem}.txt"
    json_text = json.dumps(report, sort_keys=True, indent=2) + "\n"
    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    text_path.write_text(build_text(report) + "\n", encoding="utf-8", newline="\n")
    return json_path, text_path
