"""Tools used by the graph: trend lookup, trend summary and report writing."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.state import TrendPoint, TrendSummary
from app.db.models import CensusSale

SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9_-]+$")
PERCENT_QUANTUM = Decimal("0.01")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ReportPathError(ValueError):
    """The configured report path or run id is not safe for a file name."""


async def trend_lookup(session: AsyncSession, category: str, months: int) -> list[TrendPoint]:
    """Return up to `months` points for a category, newest first."""
    rows = (
        (
            await session.execute(
                select(CensusSale)
                .where(CensusSale.category == category)
                .order_by(CensusSale.period.desc())
                .limit(max(months, 1))
            )
        )
        .scalars()
        .all()
    )
    return [
        TrendPoint(
            series_code=row.series_code,
            period=row.period,
            value_usd_millions=row.value_usd_millions,
            seasonally_adj=row.seasonally_adj,
            error_data=row.error_data,
        )
        for row in rows
    ]


def trend_summary(points: list[TrendPoint]) -> TrendSummary:
    """First, last, absolute and percent change over the points, newest first."""
    values = [point.value_usd_millions for point in points if point.value_usd_millions is not None]
    if len(values) < 2:
        return TrendSummary(points=len(values))
    first = values[-1]
    last = values[0]
    change = last - first
    percent = (change / first * 100).quantize(PERCENT_QUANTUM) if first else None
    return TrendSummary(
        first=first,
        last=last,
        absolute_change=change,
        percent_change=percent,
        points=len(values),
    )


def save_report(
    reports_path: str,
    run_id: str,
    payload: dict[str, object],
    *,
    root: Path = PROJECT_ROOT,
) -> str:
    """Write the run's report once, never overwriting an existing file."""
    base = Path(reports_path)
    if base.is_absolute() or ".." in base.parts:
        raise ReportPathError("reports_path must be relative and inside the project")
    if not SAFE_RUN_ID.match(run_id):
        raise ReportPathError("run id is not safe for a file name")
    target = root / base / f"{run_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    return str(target)
