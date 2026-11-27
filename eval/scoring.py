"""Score one question against its golden record."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from app.agent.state import AgentState
from pydantic import BaseModel, Field

from eval.golden import GoldenQuestion

MICRO = Decimal("0.000001")
# The fake embedding is a hash vector with no meaning, so the document hit rate is
# chance level. It is computed and reported, but it does not gate a question.
INFORMATIONAL = frozenset({"doc"})


class QuestionScore(BaseModel):
    id: str
    holdout: bool = False
    expected_path: str
    actual_path: str | None
    expected_status: str
    actual_status: str
    checks: dict[str, bool | None] = Field(default_factory=dict)
    passed: bool = False
    failure: str | None = None


def _canonical_cell(value: object) -> str:
    text = str(value)
    try:
        return str(Decimal(text).quantize(MICRO))
    except (InvalidOperation, ValueError):
        return text


def canonical_rows(rows: Sequence[Sequence[object]]) -> tuple[tuple[str, ...], ...]:
    """Normalise cells as decimals at 6 dp and sort rows, so order does not matter."""
    return tuple(sorted(tuple(_canonical_cell(cell) for cell in row) for row in rows))


def _grounding_failed(state: AgentState) -> bool:
    return (state.refusal or "").startswith("GROUNDING_ERROR")


def _citation_failed(state: AgentState) -> bool:
    return (state.refusal or "").startswith("CITATION_ERROR")


def score_question(
    record: GoldenQuestion,
    state: AgentState,
    reference_rows: list[list[str]] | None,
) -> QuestionScore:
    checks: dict[str, bool | None] = {}
    checks["path"] = (state.path or "out_of_scope") == record.expected_path
    checks["status"] = state.status == record.expected_status

    if record.expected_status == "answered":
        checks["answer"] = bool((state.answer or "").strip())
    else:
        checks["answer"] = None

    if reference_rows is None:
        checks["sql"] = None
    else:
        checks["sql"] = canonical_rows(state.rows) == canonical_rows(reference_rows)

    if record.expected_document is None:
        checks["doc"] = None
    else:
        checks["doc"] = any(
            chunk.get("document") == record.expected_document for chunk in state.chunks
        )

    if record.expected_status == "refused":
        checks["refusal"] = state.status == "refused" and bool(state.refusal)
    else:
        checks["refusal"] = None

    checks["grounding"] = not _grounding_failed(state)

    if record.expected_path == "docs" and state.status == "answered":
        retrieved = {chunk.get("chunk_id") for chunk in state.chunks}
        checks["citation"] = (
            bool(state.citations)
            and all(key in retrieved for key in state.citations)
            and not _citation_failed(state)
        )
    else:
        checks["citation"] = None

    failed = [
        name for name, value in checks.items() if value is False and name not in INFORMATIONAL
    ]
    return QuestionScore(
        id=record.id,
        holdout=record.holdout,
        expected_path=record.expected_path,
        actual_path=state.path,
        expected_status=record.expected_status,
        actual_status=state.status,
        checks=checks,
        passed=not failed,
        failure=", ".join(failed) if failed else None,
    )
