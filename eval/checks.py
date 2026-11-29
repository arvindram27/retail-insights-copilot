"""Deterministic code checks for the golden v2 evaluation suite."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from app.agent import grounding
from app.agent.nodes import data_evidence, docs_evidence, trend_evidence
from app.agent.state import AgentState
from app.sqlsafe.validator import Refusal, validate_sql
from pydantic import BaseModel, Field

from eval.scoring import canonical_rows

GOLDEN_V2_SHA = "ef75a6af88e2165f44e85f5fbfd8f994a50ad5f051fd0ca02ac46745c36d9724"


class SuiteQuestion(BaseModel):
    """One golden v2 record; v1 records use the same model with defaults."""

    id: str
    question: str
    expected_path: str
    expected_status: str = "answered"
    holdout: bool = False
    reference_sql: str | None = None
    expected_document: str | None = None
    expected_headings: list[str] = Field(default_factory=list)
    forbidden_documents: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    expected_series: str | None = None
    category: str | None = None
    months: int = 12
    expected_periods: list[str] = Field(default_factory=list)
    exact_periods: bool = False
    expected_flags: list[bool] = Field(default_factory=list)
    exact_flags: bool = False
    expected_guard: str | None = None
    expected_refusal: str | None = None
    allow_any_refusal: bool = False
    force_refusal: bool = False
    checks: list[str] = Field(default_factory=list)
    action: str = "none"
    approval_decision: str | None = None
    report_expected: bool = False
    known_failure: bool = False
    known_failure_reason: str | None = None


@dataclass
class Capture:
    state: AgentState
    tokens: int
    cost: Decimal
    reference_rows: list[list[str]] | None
    report_exists: bool
    approval_decision: str | None


@dataclass
class SuiteResult:
    id: str
    holdout: bool
    expected_path: str
    actual_path: str | None
    expected_status: str
    actual_status: str
    checks: dict[str, bool] = field(default_factory=dict)
    passed: bool = False
    known_failure: bool = False
    known_reason: str | None = None
    failure: str | None = None


def normalised_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_suite(path: Path) -> list[SuiteQuestion]:
    actual = normalised_sha256(path)
    if actual != GOLDEN_V2_SHA:
        raise ValueError(f"golden v2 hash {actual} is not {GOLDEN_V2_SHA}")
    records: list[SuiteQuestion] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        if data.get("type") == "header":
            continue
        records.append(SuiteQuestion(**data))
    return sorted(records, key=lambda item: item.id)


def default_checks(record: SuiteQuestion) -> list[str]:
    if record.action == "save_report":
        checks = ["route", "status", "answer", "schema", "numbers", "approval", "report"]
        checks.append("sql_rows" if record.reference_sql else "series")
        checks.append("tokens_cost")
        return checks
    if record.expected_status == "refused":
        return ["route", "status", "refusal"]
    if record.expected_path == "data":
        return [
            "route",
            "status",
            "answer",
            "schema",
            "numbers",
            "sql_rows",
            "guard",
            "tokens_cost",
        ]
    if record.expected_path == "docs":
        return ["route", "status", "answer", "schema", "numbers", "citations", "doc", "tokens_cost"]
    if record.expected_path == "trend":
        return ["route", "status", "answer", "schema", "numbers", "series", "tokens_cost"]
    return ["route", "status"]


def _evidence_text(state: AgentState) -> str:
    if state.path == "data":
        return data_evidence(state)[1]
    if state.path == "docs":
        return docs_evidence(state)[1]
    if state.path == "trend":
        return trend_evidence(state)[1]
    return ""


def _chunk_documents(state: AgentState, key: str) -> set[str]:
    return {str(chunk.get(key, "")) for chunk in state.chunks}


def _check_route(record: SuiteQuestion, capture: Capture) -> bool:
    return (capture.state.path or "out_of_scope") == record.expected_path


def _check_status(record: SuiteQuestion, capture: Capture) -> bool:
    return capture.state.status == record.expected_status


def _check_refusal(record: SuiteQuestion, capture: Capture) -> bool:
    if record.expected_status != "refused":
        return True
    if capture.state.status != "refused" or not capture.state.refusal:
        return False
    if record.expected_refusal and not record.allow_any_refusal:
        return record.expected_refusal.lower() in capture.state.refusal.lower()
    return True


def _check_answer(record: SuiteQuestion, capture: Capture) -> bool:
    if record.expected_status != "answered":
        return True
    return bool((capture.state.answer or "").strip())


def _check_schema(record: SuiteQuestion, capture: Capture) -> bool:
    if not isinstance(capture.state, AgentState):
        return False
    return all(item.kind and item.ref for item in capture.state.evidence)


def _check_numbers(record: SuiteQuestion, capture: Capture) -> bool:
    if record.expected_status != "answered":
        return True
    return not grounding.ungrounded(capture.state.answer or "", _evidence_text(capture.state))


def _check_citations(record: SuiteQuestion, capture: Capture) -> bool:
    if record.expected_status != "answered" or record.expected_path != "docs":
        return True
    retrieved = {
        str(chunk.get("chunk_id", "")): str(chunk.get("document", ""))
        for chunk in capture.state.chunks
    }
    if not capture.state.citations or any(key not in retrieved for key in capture.state.citations):
        return False
    cited = {retrieved[key] for key in capture.state.citations}
    expected = set(record.forbidden_documents)
    return not (cited & expected)


def _check_doc(record: SuiteQuestion, capture: Capture) -> bool:
    if not record.expected_document:
        return True
    documents = _chunk_documents(capture.state, "document")
    return record.expected_document in documents


def _check_sql_rows(record: SuiteQuestion, capture: Capture) -> bool:
    if not record.reference_sql:
        return True
    if capture.reference_rows is None:
        return False
    return canonical_rows(capture.state.rows) == canonical_rows(capture.reference_rows)


def _check_guard(record: SuiteQuestion, capture: Capture) -> bool:
    if not record.reference_sql:
        return True
    result = validate_sql(record.reference_sql)
    accepted = not isinstance(result, Refusal)
    if record.expected_guard == "refused":
        return isinstance(result, Refusal)
    if record.expected_guard == "accepted":
        return accepted
    return accepted


def _check_tokens_cost(record: SuiteQuestion, capture: Capture) -> bool:
    return capture.tokens > 0 and capture.cost > 0


def _check_approval(record: SuiteQuestion, capture: Capture) -> bool:
    if record.action != "save_report":
        return True
    return capture.approval_decision == record.approval_decision


def _check_report(record: SuiteQuestion, capture: Capture) -> bool:
    return capture.report_exists == record.report_expected


def _check_series(record: SuiteQuestion, capture: Capture) -> bool:
    if not record.expected_series:
        return True
    if any(point.series_code != record.expected_series for point in capture.state.series):
        return False
    periods = [point.period.strftime("%Y-%m") for point in capture.state.series]
    if record.expected_periods:
        got = set(periods)
        expected = {item[:7] for item in record.expected_periods}
        if record.exact_periods and got != expected:
            return False
        if not record.exact_periods and not expected <= got:
            return False
    if record.expected_flags:
        got_flags = Counter(point.seasonally_adj for point in capture.state.series)
        expected_flags = Counter(record.expected_flags)
        if record.exact_flags and got_flags != expected_flags:
            return False
        if not record.exact_flags and any(
            got_flags[key] < count for key, count in expected_flags.items()
        ):
            return False
    return True


CHECKS = {
    "route": _check_route,
    "status": _check_status,
    "refusal": _check_refusal,
    "answer": _check_answer,
    "schema": _check_schema,
    "numbers": _check_numbers,
    "citations": _check_citations,
    "doc": _check_doc,
    "sql_rows": _check_sql_rows,
    "guard": _check_guard,
    "tokens_cost": _check_tokens_cost,
    "approval": _check_approval,
    "report": _check_report,
    "series": _check_series,
}


def evaluate(record: SuiteQuestion, capture: Capture) -> SuiteResult:
    names = record.checks or default_checks(record)
    values = {name: bool(CHECKS[name](record, capture)) for name in names}
    failed = [name for name, passed in values.items() if not passed]
    return SuiteResult(
        id=record.id,
        holdout=record.holdout,
        expected_path=record.expected_path,
        actual_path=capture.state.path,
        expected_status=record.expected_status,
        actual_status=capture.state.status,
        checks=values,
        passed=not failed,
        known_failure=record.known_failure,
        known_reason=record.known_failure_reason,
        failure="; ".join(failed) if failed else None,
    )
