"""Dependencies for the API: settings, session, provider and budget bank."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import Run
from app.llm.base import LLMProvider
from app.llm.budget import BudgetBank, BudgetLimits, PriceBook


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
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> BudgetBank:
    """Seed the bank from the runs table so the day ledger survives restarts."""
    start, end = utc_day_bounds(datetime.now(UTC))
    result = await session.execute(
        select(func.sum(Run.tokens), func.sum(Run.cost_est)).where(
            Run.created_at >= start,
            Run.created_at < end,
        )
    )
    tokens, cost = result.one()
    bank = BudgetBank(build_limits(settings), build_prices(settings))
    bank.seed_day(int(tokens or 0), Decimal(str(cost or 0)))
    return bank
