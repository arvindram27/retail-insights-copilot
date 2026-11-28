"""Runs a validated read-only query on the test database.

Every execution goes through _execute. There is no database role, statement
timeout or read-only transaction at P2; those are P9 items (SA-008, SA-009).
"""

from __future__ import annotations

import sqlite3
from typing import Any

from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.sqlsafe.validator import Refusal, validate_sql

DEFAULT_MAX_ROWS = 1000


class QueryResult(BaseModel):
    """Rows returned by an accepted query, capped by the enforced LIMIT."""

    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    sql: str


class QueryError(Exception):
    """The database rejected a query that had passed validation."""

    def __init__(self, message: str, sql: str) -> None:
        self.sql = sql
        super().__init__(message)


async def _execute(session: AsyncSession, sql: str) -> Any:
    """The single execution path. Tests spy on this function."""
    connection = await session.connection()
    return await connection.exec_driver_sql(sql)


async def run_readonly(
    session: AsyncSession,
    sql: str,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> QueryResult | Refusal:
    """Validate first, then execute. A refusal never reaches the database."""
    validated = validate_sql(sql, max_rows=max_rows)
    if isinstance(validated, Refusal):
        return validated
    try:
        result = await _execute(session, validated.sql)
        rows = result.all()[:max_rows]
        columns = list(result.keys())
    except (SQLAlchemyError, sqlite3.Error) as error:
        raise QueryError(str(error), validated.sql) from error
    return QueryResult(
        columns=columns,
        rows=[list(row) for row in rows],
        row_count=len(rows),
        sql=validated.sql,
    )
