"""Durable daily budget ledger tests."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from app.api.deps import estimate_usage, reserve_budget, settle_budget, utc_day
from app.core.config import Settings
from app.db.models import Base, BudgetLedger
from app.llm.base import Usage, estimate_tokens
from app.llm.budget import BudgetExceeded
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "budget_max_tokens_per_run": 100000,
        "budget_max_cost_usd_per_run": Decimal("1"),
        "budget_max_tokens_per_day": 1000000,
        "budget_max_cost_usd_per_day": Decimal("10"),
        "price_input_usd_per_1k": Decimal("0.001"),
        "price_output_usd_per_1k": Decimal("0.002"),
    }
    values.update(overrides)
    return Settings(**values)


async def test_request_over_day_cap_is_refused(
    api_client_factory,
    session: AsyncSession,
) -> None:
    day = utc_day()
    session.add(BudgetLedger(day=day, tokens=1000, cost_usd=Decimal("0")))
    await session.commit()
    _, client = await api_client_factory(_settings(budget_max_tokens_per_day=1000))

    response = await client.post("/ask", json={"question": "hello"})

    body = response.json()
    assert body["status"] == "refused"
    assert body["refusal"]["code"] == "REFUSED"
    assert "day" in body["refusal"]["reason"]
    query = select(BudgetLedger).where(BudgetLedger.day == day)
    row = (await session.execute(query)).scalar_one()
    assert row.tokens == 1000
    assert row.cost_usd == Decimal("0")


async def test_concurrent_reservations_serialise_on_sqlite(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path / 'budget.db'}"
    engine = create_async_engine(url, connect_args={"timeout": 5})
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        settings = _settings(
            budget_max_tokens_per_day=60,
            budget_max_cost_usd_per_day=Decimal("100"),
        )
        estimate = Usage(input_tokens=10, output_tokens=10)

        async def reserve() -> bool:
            async with factory() as session:
                try:
                    await reserve_budget(session, settings, estimate)
                except BudgetExceeded:
                    return False
                return True

        results = await asyncio.gather(*(reserve() for _ in range(5)))
        async with factory() as session:
            row = (await session.execute(select(BudgetLedger))).scalar_one()
    finally:
        await engine.dispose()

    assert results.count(True) == 3
    assert results.count(False) == 2
    assert row.tokens == 60
    assert row.cost_usd == Decimal("0.00009")


async def test_settlement_replaces_the_estimate(session: AsyncSession) -> None:
    reservation = await reserve_budget(
        session,
        _settings(),
        Usage(input_tokens=10, output_tokens=10),
    )

    await settle_budget(session, reservation, 7, Decimal("0.000007"))

    query = select(BudgetLedger).where(BudgetLedger.day == reservation.day)
    row = (await session.execute(query)).scalar_one()
    assert row.tokens == 7
    assert row.cost_usd == Decimal("0.000007")


async def test_refused_request_releases_its_reservation(
    api_client_factory,
    session: AsyncSession,
) -> None:
    _, client = await api_client_factory(_settings(budget_max_tokens_per_run=0))

    response = await client.post("/ask", json={"question": "hello"})

    assert response.json()["status"] == "refused"
    row = (await session.execute(select(BudgetLedger))).scalar_one()
    assert row.tokens == 0
    assert row.cost_usd == Decimal("0")


async def test_new_utc_day_starts_a_fresh_row(session: AsyncSession) -> None:
    now = [datetime(2026, 1, 1, 23, 0, tzinfo=UTC)]
    estimate = Usage(input_tokens=5, output_tokens=5)

    first = await reserve_budget(session, _settings(), estimate, clock=lambda: now[0])
    now[0] = now[0] + timedelta(hours=2)
    second = await reserve_budget(session, _settings(), estimate, clock=lambda: now[0])

    query = select(BudgetLedger).order_by(BudgetLedger.day)
    rows = (await session.execute(query)).scalars().all()
    assert [row.day for row in rows] == [date(2026, 1, 1), date(2026, 1, 2)]
    assert first.day != second.day
    assert [row.tokens for row in rows] == [10, 10]


async def test_priced_reservation_has_non_zero_cost(session: AsyncSession) -> None:
    reservation = await reserve_budget(
        session,
        _settings(),
        Usage(input_tokens=1000, output_tokens=100),
    )

    assert reservation.cost_usd > 0
    query = select(BudgetLedger).where(BudgetLedger.day == reservation.day)
    row = (await session.execute(query)).scalar_one()
    assert row.cost_usd > 0


async def test_priced_settlement_keeps_non_zero_cost(session: AsyncSession) -> None:
    reservation = await reserve_budget(
        session,
        _settings(),
        Usage(input_tokens=1000, output_tokens=100),
    )

    await settle_budget(session, reservation, 500, Decimal("0.0005"))

    query = select(BudgetLedger).where(BudgetLedger.day == reservation.day)
    row = (await session.execute(query)).scalar_one()
    assert row.cost_usd == Decimal("0.0005")
    assert row.cost_usd > 0


async def test_corrected_estimate_fits_live_caps(session: AsyncSession) -> None:
    settings = _settings(
        llm_max_output_tokens=256,
        budget_max_tokens_per_run=6000,
        budget_max_cost_usd_per_run=Decimal("0.05"),
        budget_max_tokens_per_day=25000,
        budget_max_cost_usd_per_day=Decimal("0.90"),
    )
    question = "x" * 400
    estimate = estimate_usage(question, settings)

    assert estimate.input_tokens >= 2 * estimate_tokens(question)
    assert estimate.total_tokens < 6000
    for _ in range(4):
        await reserve_budget(session, settings, estimate)

    query = select(BudgetLedger).where(BudgetLedger.day == utc_day())
    row = (await session.execute(query)).scalar_one()
    assert row.tokens == 4 * estimate.total_tokens
    assert row.tokens < 25000
