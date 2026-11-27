"""SQL path tests: guard refusal, retry once, evidence."""

from __future__ import annotations

import types

from app.agent import nodes
from app.agent.state import AgentState
from app.sqlsafe.executor import QueryError
from sqlalchemy.ext.asyncio import AsyncSession


async def test_valid_sql_is_accepted() -> None:
    update = await nodes.validate_sql_node(
        AgentState(run_id="r", question="q", sql="SELECT name FROM products"),
        deps=None,
    )

    assert "sql" in update
    assert "LIMIT 1000" in str(update["sql"])


async def test_guard_refusal_sets_refused() -> None:
    update = await nodes.validate_sql_node(
        AgentState(run_id="r", question="q", sql="DROP TABLE products"),
        deps=None,
    )

    assert update["status"] == "refused"
    assert "R004" in str(update["refusal"])


def test_guard_refusal_routes_to_compose() -> None:
    state = AgentState(run_id="r", question="q", status="refused")

    assert nodes.route_validate(state) == "compose"


async def test_execution_failure_asks_for_one_retry(session: AsyncSession, monkeypatch) -> None:
    async def boom(*args: object, **kwargs: object) -> None:
        raise QueryError("boom", "SELECT 1")

    monkeypatch.setattr(nodes, "run_readonly", boom)
    deps = types.SimpleNamespace(session=session)

    update = await nodes.run_sql_node(
        AgentState(run_id="r", question="q", sql="SELECT 1", attempts=0),
        deps=deps,
    )

    assert update["attempts"] == 1
    assert update["sql_error"] == "boom"
    assert "status" not in update
    assert nodes.route_sql_result(AgentState(run_id="r", question="q", sql_error="boom")) == (
        "plan_sql"
    )


async def test_second_execution_failure_refuses(session: AsyncSession, monkeypatch) -> None:
    async def boom(*args: object, **kwargs: object) -> None:
        raise QueryError("boom again", "SELECT 1")

    monkeypatch.setattr(nodes, "run_readonly", boom)
    deps = types.SimpleNamespace(session=session)

    update = await nodes.run_sql_node(
        AgentState(run_id="r", question="q", sql="SELECT 1", attempts=1),
        deps=deps,
    )

    assert update["status"] == "refused"
    assert update["attempts"] == 2


async def test_rows_become_evidence(session: AsyncSession) -> None:
    deps = types.SimpleNamespace(session=session)

    update = await nodes.run_sql_node(
        AgentState(run_id="r", question="q", sql="SELECT 1 AS one", attempts=0),
        deps=deps,
    )

    assert update["row_count"] == 1
    assert update["rows"] == [["1"]]
