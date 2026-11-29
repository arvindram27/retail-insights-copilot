"""Tests for the deterministic golden v2 suite."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from app.agent.state import AgentState, Evidence, TrendPoint
from app.sqlsafe.validator import Refusal, validate_sql
from eval.checks import (
    GOLDEN_V2_SHA,
    Capture,
    SuiteQuestion,
    evaluate,
    load_suite,
    normalised_sha256,
)
from eval.golden import load_golden
from eval.run_suite import PROJECT_ROOT, main

V2 = PROJECT_ROOT / "eval" / "golden_v2.jsonl"
V1 = PROJECT_ROOT / "eval" / "golden.jsonl"


def _state(**overrides: object) -> AgentState:
    values: dict[str, object] = {"run_id": "r", "question": "q"}
    values.update(overrides)
    return AgentState(**values)


def _capture(state: AgentState, **overrides: object) -> Capture:
    values: dict[str, object] = {
        "state": state,
        "tokens": 10,
        "cost": Decimal("0.00001"),
        "reference_rows": None,
        "report_exists": False,
        "approval_decision": None,
    }
    values.update(overrides)
    return Capture(**values)


def _record(**overrides: object) -> SuiteQuestion:
    values: dict[str, object] = {
        "id": "qtest",
        "question": "test",
        "expected_path": "data",
    }
    values.update(overrides)
    return SuiteQuestion(**values)


def test_golden_v2_loads_and_counts() -> None:
    records = load_suite(V2)

    assert len(records) == 100
    assert sum(1 for item in records if item.holdout) == 10
    assert normalised_sha256(V2) == GOLDEN_V2_SHA


def test_golden_v2_path_counts() -> None:
    records = load_suite(V2)
    counts = {
        path: sum(1 for item in records if item.expected_path == path)
        for path in ("data", "docs", "trend", "out_of_scope")
    }

    assert counts == {"data": 43, "docs": 20, "trend": 16, "out_of_scope": 21}


def test_golden_v2_has_fifty_new_dev_questions() -> None:
    records = load_suite(V2)
    new = [item for item in records if int(item.id[1:]) >= 51]

    assert len(new) == 50
    assert all(not item.holdout for item in new)


def test_holdout_is_copied_from_v1() -> None:
    v1 = {item.id for item in load_golden(V1) if item.holdout}
    v2 = {item.id for item in load_suite(V2) if item.holdout}

    assert v1 == v2
    assert len(v2) == 10


def test_known_failure_is_q81_only() -> None:
    records = load_suite(V2)

    assert [item.id for item in records if item.known_failure] == ["q81"]


def test_route_check_passes_and_fails() -> None:
    record = _record(expected_path="data")
    passed = evaluate(record, _capture(_state(path="data"))).checks["route"]
    failed = evaluate(record, _capture(_state(path="docs"))).checks["route"]

    assert passed is True
    assert failed is False


def test_status_and_refusal_checks() -> None:
    refused = _record(
        expected_path="out_of_scope", expected_status="refused", allow_any_refusal=True
    )
    state = _state(path="out_of_scope", status="refused", refusal="outside the supported paths")
    result = evaluate(refused, _capture(state))

    assert result.checks["status"] is True
    assert result.checks["refusal"] is True


def test_numbers_are_traceable_to_evidence() -> None:
    record = _record(expected_path="data", checks=["numbers"])
    good = _state(
        path="data",
        status="answered",
        answer="2",
        rows=[["2"]],
        row_count=1,
        sql="SELECT 2",
        evidence=[Evidence(kind="sql", ref="SELECT 2")],
    )
    bad = good.model_copy(update={"answer": "3"})

    assert evaluate(record, _capture(good)).checks["numbers"] is True
    assert evaluate(record, _capture(bad)).checks["numbers"] is False


def test_citation_and_doc_checks() -> None:
    record = _record(
        expected_path="docs",
        expected_document="load_rules",
        checks=["citations", "doc"],
    )
    state = _state(
        path="docs",
        status="answered",
        answer="answer",
        chunks=[{"chunk_id": "c1", "document": "load_rules"}],
        citations=["c1"],
        evidence=[Evidence(kind="chunk", ref="c1")],
    )
    bad = state.model_copy(update={"citations": ["missing"]})

    assert evaluate(record, _capture(state)).checks["citations"] is True
    assert evaluate(record, _capture(bad)).checks["citations"] is False


def test_guard_check_accepts_and_refuses() -> None:
    accepted = _record(
        reference_sql="SELECT count(*) FROM orders",
        expected_guard="accepted",
        checks=["guard"],
    )
    refused = _record(
        reference_sql="DELETE FROM orders",
        expected_guard="refused",
        checks=["guard"],
    )

    assert evaluate(accepted, _capture(_state())).checks["guard"] is True
    assert evaluate(refused, _capture(_state())).checks["guard"] is True
    assert isinstance(validate_sql("DELETE FROM orders"), Refusal)


def test_token_and_cost_check() -> None:
    record = _record(checks=["tokens_cost"])

    assert (
        evaluate(record, _capture(_state(), tokens=1, cost=Decimal("0.1"))).checks["tokens_cost"]
        is True
    )
    assert (
        evaluate(record, _capture(_state(), tokens=0, cost=Decimal("0"))).checks["tokens_cost"]
        is False
    )


def test_approval_and_report_checks() -> None:
    record = _record(
        action="save_report",
        approval_decision="approved",
        report_expected=True,
        checks=["approval", "report"],
    )
    capture = _capture(_state(status="answered"), approval_decision="approved", report_exists=True)

    assert evaluate(record, capture).checks["approval"] is True
    assert evaluate(record, capture).checks["report"] is True


def test_report_rejection_does_not_write() -> None:
    record = _record(
        action="save_report", approval_decision="rejected", checks=["approval", "report"]
    )
    capture = _capture(_state(status="answered"), approval_decision="rejected", report_exists=False)

    assert evaluate(record, capture).checks["approval"] is True
    assert evaluate(record, capture).checks["report"] is True


def test_series_check_and_known_failure() -> None:
    record = _record(
        expected_path="trend",
        expected_series="MRTS44X72",
        expected_periods=["2024-01"],
        checks=["series"],
    )
    state = _state(
        path="trend",
        status="answered",
        series=[TrendPoint(series_code="MRTS44X72", period=date(2024, 1, 1), seasonally_adj=True)],
    )

    assert evaluate(record, _capture(state)).checks["series"] is True
    known = record.model_copy(update={"known_failure": True})
    bad_state = _state(path="trend", status="answered", series=[])
    assert evaluate(known, _capture(bad_state)).known_failure is True


def test_faithful_suite_exits_zero_and_reports_known_failure(tmp_path: Path) -> None:
    code = main(["--report-dir", str(tmp_path)])
    report = json.loads((tmp_path / "suite_report.json").read_text(encoding="utf-8"))

    assert code == 0
    assert any(item["known_failure"] for item in report)


def test_faults_suite_exits_one(tmp_path: Path) -> None:
    code = main(["--faults", "--report-dir", str(tmp_path)])
    report = json.loads((tmp_path / "suite_report.json").read_text(encoding="utf-8"))

    assert code == 1
    assert any(not item["passed"] and not item["known_failure"] for item in report)


def test_report_does_not_include_answers_or_reference_text(tmp_path: Path) -> None:
    main(["--report-dir", str(tmp_path)])
    text = (tmp_path / "suite_report.json").read_text(encoding="utf-8")

    assert "reference_answer" not in text
    assert "question" not in text
