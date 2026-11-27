"""Load and validate the frozen golden question set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

GOLDEN_SHA = "a583dc1244b64113712c482faf30fb10b620576dd565c734ab4eeb4bcf08d264"
HOLDOUT_STEP = 5


class GoldenMismatch(RuntimeError):
    """The golden file is not the frozen one this harness was written for."""


class GoldenQuestion(BaseModel):
    id: str
    question: str
    expected_path: str
    holdout: bool = False
    expected_status: str = "answered"
    reference_sql: str | None = None
    expected_document: str | None = None
    expected_series: str | None = None


def normalised_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_golden(path: Path) -> list[GoldenQuestion]:
    actual = normalised_sha256(path)
    if actual != GOLDEN_SHA:
        raise GoldenMismatch(f"golden hash {actual} is not {GOLDEN_SHA}")
    questions: list[GoldenQuestion] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("type") == "header":
            continue
        questions.append(GoldenQuestion(**record))
    return sorted(questions, key=lambda item: item.id)
