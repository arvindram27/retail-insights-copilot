"""Dependencies for the API: settings, session, provider and budget bank."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import BudgetLedger
from app.llm.base import LLMProvider, Usage
from app.llm.budget import (
    MICRO,
    BudgetBank,
    BudgetExceeded,
    BudgetLimits,
    PriceBook,
    budget_tokens,
)


def resolve_database_url(settings: Settings) -> str:
    """Fall back to a project-local SQLite file, never outside the project."""
    if settings.database_url:
        return settings.database_url
    return "sqlite+aiosqlite:///./local.db"


def utc_day_bounds(now: datetime) -> tuple[datetime, datetime]:
    """Return the UTC day window.

    models.utcnow() writes aware UTC datetimes and SQLite stores that same
    wall clock, so aware UTC bounds compare correctly with created_at (C6).
    """
    start = datetime.combine(now.date(), time.min, tzinfo=UTC)
    return start, start + timedelta(days=1)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_provider(request: Request) -> LLMProvider:
    return request.app.state.provider


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory = request.app.state.session_factory
    async with factory() as session:
        yield session


def build_limits(settings: Settings) -> BudgetLimits:
    return BudgetLimits(
        max_tokens_per_run=settings.budget_max_tokens_per_run,
        max_cost_usd_per_run=settings.budget_max_cost_usd_per_run,
        max_tokens_per_day=settings.budget_max_tokens_per_day,
        max_cost_usd_per_day=settings.budget_max_cost_usd_per_day,
    )


def build_prices(settings: Settings) -> PriceBook:
    return PriceBook(
        input_usd_per_1k=settings.price_input_usd_per_1k,
        output_usd_per_1k=settings.price_output_usd_per_1k,
    )


async def get_budget(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> BudgetBank:
    """Per-run and per-call bank. The durable ledger owns the day cap."""
    return BudgetBank(build_limits(settings), build_prices(settings))


@dataclass(frozen=True)
class BudgetReservation:
    """What one request put on the ledger and must settle or release."""

    day: date
    tokens: int
    cost_usd: Decimal


def utc_day(now: datetime | None = None) -> date:
    """The UTC day key, the same clock as runs.created_at."""
    return utc_day_bounds(now or datetime.now(UTC))[0].date()


RESERVATION_INPUT_OVERHEAD = 1200
MAX_MODEL_CALLS_PER_REQUEST = 4


def estimate_usage(question: str, settings: Settings) -> Usage:
    """Reserve the question, the prompt overhead and the maximum call outputs."""
    return Usage(
        input_tokens=budget_tokens(question) + RESERVATION_INPUT_OVERHEAD,
        output_tokens=settings.llm_max_output_tokens * MAX_MODEL_CALLS_PER_REQUEST,
    )


def _usage_cost(usage: Usage, prices: PriceBook) -> Decimal:
    cost = (
        Decimal(usage.input_tokens) / Decimal(1000) * prices.input_usd_per_1k
        + Decimal(usage.output_tokens) / Decimal(1000) * prices.output_usd_per_1k
    )
    return cost.quantize(MICRO)


async def reserve_budget(
    session: AsyncSession,
    settings: Settings,
    estimated: Usage,
    *,
    clock: Callable[[], datetime] | None = None,
) -> BudgetReservation:
    """Insert the day row and reserve in one transaction.

    The conditional UPDATE is both the check and the reserve, so SQLite's
    write lock (and Postgres's row lock at P9) serialises concurrent requests.
    """
    limits = build_limits(settings)
    tokens = estimated.total_tokens
    cost = _usage_cost(estimated, build_prices(settings))
    now = clock() if clock is not None else datetime.now(UTC)
    day = utc_day(now)
    await session.execute(
        sqlite_insert(BudgetLedger)
        .values(day=day, tokens=0, cost_usd=Decimal("0"))
        .on_conflict_do_nothing(index_elements=["day"])
    )
    result = await session.execute(
        update(BudgetLedger)
        .where(
            BudgetLedger.day == day,
            BudgetLedger.tokens + tokens <= limits.max_tokens_per_day,
            BudgetLedger.cost_usd + cost <= limits.max_cost_usd_per_day,
        )
        .values(
            tokens=BudgetLedger.tokens + tokens,
            cost_usd=BudgetLedger.cost_usd + cost,
        )
    )
    if result.rowcount == 0:
        await session.rollback()
        used = await _ledger_tokens(session, day)
        raise BudgetExceeded("day", limits.max_tokens_per_day, used)
    await session.commit()
    return BudgetReservation(day=day, tokens=tokens, cost_usd=cost)


async def _ledger_tokens(session: AsyncSession, day: date) -> int:
    result = await session.execute(select(BudgetLedger.tokens).where(BudgetLedger.day == day))
    return int(result.scalar_one_or_none() or 0)


async def settle_budget(
    session: AsyncSession,
    reservation: BudgetReservation,
    tokens: int,
    cost_usd: Decimal,
) -> None:
    """Replace this request's estimate with what it actually spent."""
    await session.execute(
        update(BudgetLedger)
        .where(BudgetLedger.day == reservation.day)
        .values(
            tokens=BudgetLedger.tokens - reservation.tokens + tokens,
            cost_usd=BudgetLedger.cost_usd - reservation.cost_usd + cost_usd,
        )
    )
    await session.commit()


async def release_budget(session: AsyncSession, reservation: BudgetReservation) -> None:
    """Return a reservation that made no billable call."""
    await session.execute(
        update(BudgetLedger)
        .where(BudgetLedger.day == reservation.day)
        .values(
            tokens=BudgetLedger.tokens - reservation.tokens,
            cost_usd=BudgetLedger.cost_usd - reservation.cost_usd,
        )
    )
    await session.commit()
