"""Scoring tests: one known right and one known wrong case per dimension."""

from __future__ import annotations

from app.agent.state import AgentState
from eval.golden import GoldenQuestion
from eval.scoring import canonical_rows, score_question


def _record(**overrides: object) -> GoldenQuestion:
    values: dict[str, object] = {"id": "q01", "question": "q", "expected_path": "data"}
    values.update(overrides)
    return GoldenQuestion(**values)


def _state(**overrides: object) -> AgentState:
    values: dict[str, object] = {"run_id": "r", "question": "q"}
    values.update(overrides)
    return AgentState(**values)


def test_path_ok() -> None:
    score = score_question(_record(), _state(path="data"), None)

    assert score.checks["path"] is True


def test_path_wrong() -> None:
    score = score_question(_record(), _state(path="docs"), None)

    assert score.checks["path"] is False
    assert score.passed is False


def test_sql_match_is_order_insensitive() -> None:
    score = score_question(_record(), _state(rows=[["2"], ["1"]]), [["1"], ["2"]])

    assert score.checks["sql"] is True


def test_sql_numeric_normalisation() -> None:
    score = score_question(_record(), _state(rows=[["1"]]), [["1.0"]])

    assert score.checks["sql"] is True
    assert canonical_rows([["1"]]) == canonical_rows([["1.0"]])


def test_sql_mismatch() -> None:
    score = score_question(_record(), _state(rows=[["3"]]), [["1"]])

    assert score.checks["sql"] is False


def test_doc_hit() -> None:
    record = _record(expected_path="docs", expected_document="data_dictionary")
    state = _state(path="docs", chunks=[{"chunk_id": "c1", "document": "data_dictionary"}])

    score = score_question(record, state, None)

    assert score.checks["doc"] is True


def test_doc_miss() -> None:
    record = _record(expected_path="docs", expected_document="data_dictionary")
    state = _state(
        path="docs",
        status="answered",
        answer="see",
        citations=["c1"],
        chunks=[{"chunk_id": "c1", "document": "load_rules"}],
    )

    score = score_question(record, state, None)

    assert score.checks["doc"] is False
    assert score.passed is True


def test_refusal_ok() -> None:
    record = _record(expected_path="out_of_scope", expected_status="refused")
    state = _state(path="out_of_scope", status="refused", refusal="outside the paths")

    score = score_question(record, state, None)

    assert score.checks["refusal"] is True
    assert score.passed is True


def test_refusal_wrong() -> None:
    record = _record(expected_path="out_of_scope", expected_status="refused")
    state = _state(path="out_of_scope", status="answered", answer="something")

    score = score_question(record, state, None)

    assert score.checks["refusal"] is False
    assert score.passed is False


def test_grounding_failure() -> None:
    state = _state(status="refused", refusal="GROUNDING_ERROR: 999")

    score = score_question(_record(), state, None)

    assert score.checks["grounding"] is False


def test_unknown_citation_fails() -> None:
    record = _record(expected_path="docs")
    state = _state(
        path="docs",
        status="answered",
        answer="see",
        chunks=[{"chunk_id": "c1", "document": "data_dictionary"}],
        citations=["nope"],
    )

    score = score_question(record, state, None)

    assert score.checks["citation"] is False


def test_citation_not_applicable_for_data() -> None:
    score = score_question(_record(), _state(path="data"), None)

    assert score.checks["citation"] is None


def test_all_checks_pass() -> None:
    state = _state(path="data", status="answered", answer="rows", rows=[["1"]])

    score = score_question(_record(), state, [["1"]])

    assert score.passed is True
    assert score.failure is None


def test_holdout_flag_is_carried() -> None:
    score = score_question(_record(holdout=True), _state(path="data"), None)

    assert score.holdout is True
