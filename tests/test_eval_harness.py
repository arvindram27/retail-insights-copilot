"""Harness tests: faithful run, fault run and stability."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from app.db.models import Base
from app.loaders.loader import (
    load_census,
    load_off_products,
    load_order_items,
    load_orders,
    load_products,
)
from app.sqlsafe.executor import run_readonly
from app.sqlsafe.validator import Refusal, validate_sql
from eval.golden import GoldenMismatch, load_golden
from eval.harness import run_all
from eval.provider import FAULTS, WRONG_SQL
from eval.scoring import canonical_rows
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = PROJECT_ROOT / "eval" / "golden.jsonl"
FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
DOCS = PROJECT_ROOT / "docs" / "methodology"
FIXED_AT = datetime(2026, 1, 1, tzinfo=UTC)


async def test_faithful_run_passes_everything() -> None:
    scores = await run_all(GOLDEN, FIXTURES, DOCS)

    assert len(scores) == 50
    assert all(score.passed for score in scores)
    for name in ("path", "status", "answer", "sql", "refusal", "grounding", "citation"):
        values = [score.checks.get(name) for score in scores]
        applicable = [value for value in values if value is not None]
        assert all(applicable), name


async def test_doc_misses_are_reported_not_counted() -> None:
    scores = await run_all(GOLDEN, FIXTURES, DOCS)
    missed = sorted(score.id for score in scores if score.checks.get("doc") is False)

    assert missed == ["q10", "q28"]
    assert all(score.passed for score in scores if score.id in missed)


async def test_fault_run_fails_exactly_the_fault_ids() -> None:
    scores = await run_all(GOLDEN, FIXTURES, DOCS, faults=True)
    failed = {score.id for score in scores if not score.passed}

    assert failed == set(FAULTS)


async def test_fault_run_passes_the_rest() -> None:
    scores = await run_all(GOLDEN, FIXTURES, DOCS, faults=True)
    passed = [score for score in scores if score.passed]

    assert len(passed) == 42


async def test_two_runs_are_identical() -> None:
    first = await run_all(GOLDEN, FIXTURES, DOCS)
    second = await run_all(GOLDEN, FIXTURES, DOCS)

    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]


async def test_holdout_split_is_ten_of_fifty() -> None:
    scores = await run_all(GOLDEN, FIXTURES, DOCS)

    assert sum(1 for score in scores if score.holdout) == 10
    assert sum(1 for score in scores if not score.holdout) == 40


def test_golden_guard_rejects_edited_file(tmp_path: Path) -> None:
    edited = tmp_path / "golden.jsonl"
    text = GOLDEN.read_text(encoding="utf-8")
    edited.write_text(text.replace('"q01"', '"q99"'), encoding="utf-8")

    with pytest.raises(GoldenMismatch):
        load_golden(edited)


def test_reference_rows_are_loaded(tmp_path: Path) -> None:
    records = load_golden(GOLDEN)
    data_records = [record for record in records if record.reference_sql]

    assert len(data_records) == 23
    assert all("SELECT" in str(record.reference_sql).upper() for record in data_records)


def test_scores_are_json_serialisable() -> None:
    scores = [
        {
            "id": "q01",
            "holdout": False,
            "checks": {"path": True},
            "passed": True,
            "failure": None,
        }
    ]
    text = json.dumps(scores, sort_keys=True)

    assert '"q01"' in text


async def _rows(session: object, sql: str) -> tuple[tuple[str, ...], ...]:
    guard = validate_sql(sql)
    assert not isinstance(guard, Refusal)
    result = await run_readonly(session, sql)
    assert not isinstance(result, Refusal)
    return canonical_rows(result.rows)


async def test_fault_sql_differs_from_every_reference() -> None:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            instacart = FIXTURES / "instacart"
            await load_products(
                session,
                instacart / "products.csv",
                instacart / "aisles.csv",
                instacart / "departments.csv",
            )
            await load_orders(session, instacart / "orders.csv")
            await load_order_items(session, instacart / "order_products__prior.csv")
            await load_off_products(
                session, FIXTURES / "openfoodfacts" / "products.jsonl", FIXED_AT
            )
            await load_census(session, FIXTURES / "census" / "mrts.csv", FIXED_AT)
            wrong = await _rows(session, WRONG_SQL)
            references = [item for item in load_golden(GOLDEN) if item.reference_sql]
            assert len(references) == 23
            for record in references:
                assert await _rows(session, record.reference_sql) != wrong, record.id
    finally:
        await engine.dispose()
