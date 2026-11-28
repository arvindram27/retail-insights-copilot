"""Executor tests on the P1 temporary SQLite database."""

from __future__ import annotations

import sqlite3

import pytest
from app.db.models import Product
from app.sqlsafe import executor
from app.sqlsafe.executor import QueryError, QueryResult, run_readonly
from app.sqlsafe.validator import Refusal
from sqlalchemy.ext.asyncio import AsyncSession


async def _seed(session: AsyncSession) -> None:
    session.add_all(
        [
            Product(product_id=1, name="Milk", aisle="dairy", department="food"),
            Product(product_id=2, name="Bread", aisle="bakery", department="food"),
            Product(product_id=3, name="Eggs", aisle="dairy", department="food"),
        ]
    )
    await session.commit()


async def test_accepted_query_runs(session: AsyncSession) -> None:
    await _seed(session)

    result = await run_readonly(session, "SELECT name FROM products")

    assert isinstance(result, QueryResult)
    assert result.columns == ["name"]
    assert result.row_count == 3
    assert sorted(row[0] for row in result.rows) == ["Bread", "Eggs", "Milk"]


async def test_refused_query_never_executes(
    session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def spy(session_: AsyncSession, sql: str):
        calls.append(sql)
        raise AssertionError("a refused query reached the database")

    monkeypatch.setattr(executor, "_execute", spy)

    result = await run_readonly(session, "DROP TABLE products")

    assert isinstance(result, Refusal)
    assert calls == []


async def test_row_cap_is_enforced(session: AsyncSession) -> None:
    await _seed(session)

    result = await run_readonly(session, "SELECT name FROM products", max_rows=2)

    assert isinstance(result, QueryResult)
    assert result.row_count == 2


async def test_database_error_becomes_query_error(
    session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(session_: AsyncSession, sql: str):
        raise sqlite3.OperationalError("driver exploded")

    monkeypatch.setattr(executor, "_execute", boom)

    with pytest.raises(QueryError) as error:
        await run_readonly(session, "SELECT name FROM products")

    assert "driver exploded" in str(error.value)
    assert error.value.sql


async def test_unexpected_error_is_not_wrapped() -> None:
    with pytest.raises(AttributeError):
        await run_readonly(None, "SELECT name FROM products")


async def test_colon_literal_runs_unchanged(session: AsyncSession) -> None:
    result = await run_readonly(session, "SELECT 'a:b' AS v")

    assert isinstance(result, QueryResult)
    assert result.rows == [["a:b"]]


async def test_result_carries_the_validated_sql(session: AsyncSession) -> None:
    await _seed(session)

    result = await run_readonly(session, "SELECT name FROM products")

    assert isinstance(result, QueryResult)
    assert "LIMIT 1000" in result.sql
