"""API tests for /runs and /runs/{run_id}."""

from __future__ import annotations

from decimal import Decimal

from app.db.models import Run
from sqlalchemy.ext.asyncio import AsyncSession


async def _seed(
    session: AsyncSession,
    run_id: str,
    status: str = "answered",
    question: str = "q",
) -> None:
    session.add(
        Run(
            run_id=run_id,
            question=question,
            status=status,
            tokens=3,
            cost_est=Decimal("0.000100"),
            latency_ms=5,
        )
    )
    await session.commit()


async def test_runs_list_returns_rows(api_client, session: AsyncSession) -> None:
    await _seed(session, "r1")
    await _seed(session, "r2", status="refused")

    response = await api_client.get("/runs")

    body = response.json()
    assert response.status_code == 200
    assert body["total"] == 2
    assert len(body["items"]) == 2


async def test_runs_list_limit(api_client, session: AsyncSession) -> None:
    await _seed(session, "r1")
    await _seed(session, "r2")
    await _seed(session, "r3")

    response = await api_client.get("/runs", params={"limit": 2})

    body = response.json()
    assert len(body["items"]) == 2
    assert body["total"] == 3


async def test_runs_list_offset(api_client, session: AsyncSession) -> None:
    await _seed(session, "r1")
    await _seed(session, "r2")
    await _seed(session, "r3")

    response = await api_client.get("/runs", params={"offset": 2})

    assert len(response.json()["items"]) == 1


async def test_runs_list_filter_status(api_client, session: AsyncSession) -> None:
    await _seed(session, "r1", status="answered")
    await _seed(session, "r2", status="refused")

    response = await api_client.get("/runs", params={"status": "refused"})

    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["status"] == "refused"


async def test_runs_list_rejects_bad_limit(api_client) -> None:
    for value in (0, 101):
        response = await api_client.get("/runs", params={"limit": value})
        assert response.status_code == 422


async def test_run_detail_full_record(api_client, session: AsyncSession) -> None:
    await _seed(session, "r1", question="how many?")

    response = await api_client.get("/runs/r1")

    body = response.json()
    assert response.status_code == 200
    assert body["run_id"] == "r1"
    assert body["question"] == "how many?"
    assert body["tokens"] == 3


async def test_run_detail_includes_sources_and_sql(api_client, session: AsyncSession) -> None:
    session.add(
        Run(
            run_id="r1",
            question="q",
            status="answered",
            sql_text="SELECT 1",
            sources=[{"kind": "sql", "ref": "SELECT 1"}],
        )
    )
    await session.commit()

    response = await api_client.get("/runs/r1")

    body = response.json()
    assert body["sql_text"] == "SELECT 1"
    assert body["sources"] == [{"kind": "sql", "ref": "SELECT 1"}]


async def test_run_detail_404_envelope(api_client) -> None:
    response = await api_client.get("/runs/missing")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
