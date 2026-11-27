"""Freeze the golden question set so P8 cannot tune on it.

Hashes are taken after CRLF to LF. The file holds one header line and 50
questions; every 5th question id is held out.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.loaders.common import normalised_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "eval" / "golden.jsonl"
EXPECTED_SHA = "a583dc1244b64113712c482faf30fb10b620576dd565c734ab4eeb4bcf08d264"


def _lines() -> list[dict[str, object]]:
    text = GOLDEN.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_golden_checksum() -> None:
    assert normalised_sha256(GOLDEN) == EXPECTED_SHA


def test_golden_shape() -> None:
    records = _lines()
    header = records[0]
    questions = [record for record in records if record.get("type") != "header"]

    assert header["type"] == "header"
    assert 40 <= len(questions) <= 60
    assert all(record["holdout"] for record in questions[4::5])
    assert sum(1 for record in questions if record["holdout"]) == 10


def test_every_line_is_json_with_required_keys() -> None:
    for record in _lines()[1:]:
        assert {"id", "question", "expected_path", "holdout"} <= set(record)


def test_paths_are_known() -> None:
    allowed = {"data", "docs", "trend", "out_of_scope"}
    for record in _lines()[1:]:
        assert record["expected_path"] in allowed
