"""Trend path tests: series lookup, summary and composition."""

from __future__ import annotations

import types
from datetime import UTC, date, datetime
from decimal import Decimal

from app.agent import nodes, tools
from app.agent.prompts import compose_messages, trend_messages
from app.agent.state import AgentState, TrendPoint, TrendSummary
from app.db.models import CensusSale
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider, prompt_key
from app.loaders.schemas import CensusRow
from sqlalchemy.ext.asyncio import AsyncSession

LOADED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _provider() -> tuple[BudgetedProvider, FakeProvider]:
    fake = FakeProvider()
    bank = BudgetBank(
        BudgetLimits(
            max_tokens_per_run=100000,
            max_cost_usd_per_run=Decimal("1"),
            max_tokens_per_day=1000000,
            max_cost_usd_per_day=Decimal("10"),
        ),
        PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002")),
    )
    return BudgetedProvider(fake, bank, max_output_tokens=1024), fake


async def _seed(session: AsyncSession, values: list[Decimal]) -> None:
    for index, value in enumerate(values):
        row = CensusRow(
            series_code="MRTS44X72",
            period=date(2024, index + 1, 1),
            seasonally_adj=True,
            category="food",
            value_usd_millions=value,
            error_data=None,
            loaded_at=LOADED_AT,
        )
        session.add(
            CensusSale(
                series_code=row.series_code,
                period=row.period,
                seasonally_adj=row.seasonally_adj,
                category=row.category,
                value_usd_millions=row.value_usd_millions,
                error_data=row.error_data,
                loaded_at=row.loaded_at,
            )
        )
    await session.commit()


async def test_trend_lookup_returns_series(session: AsyncSession) -> None:
    await _seed(session, [Decimal("100"), Decimal("120")])
    provider, fake = _provider()
    question = "show the food trend"
    fake.script(prompt_key(trend_messages(question)), {"category": "food", "months": 6})
    deps = types.SimpleNamespace(provider=provider, session=session)

    update = await nodes.trend_lookup_node(
        AgentState(run_id="r", question=question),
        deps=deps,
    )

    assert len(update["series"]) == 2
    assert update["summary"].first == Decimal("100")
    assert update["summary"].last == Decimal("120")


async def test_trend_without_series_refuses(session: AsyncSession) -> None:
    provider, fake = _provider()
    question = "show the household trend"
    fake.script(prompt_key(trend_messages(question)), {"category": "household", "months": 6})
    deps = types.SimpleNamespace(provider=provider, session=session)

    update = await nodes.trend_lookup_node(
        AgentState(run_id="r", question=question),
        deps=deps,
    )

    assert update["status"] == "refused"


async def test_trend_summary_numbers(session: AsyncSession) -> None:
    await _seed(session, [Decimal("100"), Decimal("120")])
    points = await tools.trend_lookup(session, "food", 6)

    summary = tools.trend_summary(points)

    assert summary.absolute_change == Decimal("20")
    assert summary.percent_change == Decimal("20.00")


async def test_trend_composition_is_grounded() -> None:
    provider, fake = _provider()
    state = AgentState(
        run_id="r",
        question="q",
        path="trend",
        series=[
            TrendPoint(
                series_code="MRTS44X72",
                period=date(2024, 1, 1),
                value_usd_millions=Decimal("100"),
            ),
            TrendPoint(
                series_code="MRTS44X72",
                period=date(2024, 2, 1),
                value_usd_millions=Decimal("120"),
            ),
        ],
        summary=TrendSummary(
            first=Decimal("100"),
            last=Decimal("120"),
            absolute_change=Decimal("20"),
            percent_change=Decimal("20.00"),
            points=2,
        ),
    )
    _, evidence_text = nodes.trend_evidence(state)
    fake.script(
        prompt_key(compose_messages("q", evidence_text)),
        {
            "answer": "The series moved from 100 to 120, a change of 20 (20.00 percent).",
            "citations": [],
        },
    )

    update = await nodes.compose_node(state, deps=types.SimpleNamespace(provider=provider))

    assert update["status"] == "answered"
    assert "20.00" in str(update["answer"])


async def test_out_of_scope_refuses() -> None:
    update = await nodes.refuse_out_node(AgentState(run_id="r", question="q"), deps=None)

    assert update["status"] == "refused"
