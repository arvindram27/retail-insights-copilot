"""Run every golden question through the agent graph on a scripted provider."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from app.agent.graph import GraphDeps, run_agent
from app.agent.state import AgentState
from app.db.models import Base
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider
from app.loaders.loader import (
    load_census,
    load_off_products,
    load_order_items,
    load_orders,
    load_products,
)
from app.rag.indexer import index_documents
from app.rag.store import QdrantLocalStore
from app.sqlsafe.executor import QueryError, run_readonly
from app.sqlsafe.validator import Refusal, validate_sql
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from eval.golden import load_golden
from eval.provider import FAULTS, ScriptedEvalProvider
from eval.scoring import QuestionScore, score_question

DIM = 16
COLLECTION = "methodology"
FIXED_AT = datetime(2026, 1, 1, tzinfo=UTC)
LIMITS = BudgetLimits(
    max_tokens_per_run=1000000,
    max_cost_usd_per_run=Decimal("10"),
    max_tokens_per_day=10000000,
    max_cost_usd_per_day=Decimal("100"),
)
PRICES = PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002"))


def _budgeted(provider: object) -> BudgetedProvider:
    return BudgetedProvider(provider, BudgetBank(LIMITS, PRICES), max_output_tokens=1024)


async def _seed(session: AsyncSession, fixtures: Path) -> None:
    instacart = fixtures / "instacart"
    await load_products(
        session,
        instacart / "products.csv",
        instacart / "aisles.csv",
        instacart / "departments.csv",
    )
    await load_orders(session, instacart / "orders.csv")
    await load_order_items(session, instacart / "order_products__prior.csv")
    await load_off_products(session, fixtures / "openfoodfacts" / "products.jsonl", FIXED_AT)
    await load_census(session, fixtures / "census" / "mrts.csv", FIXED_AT)


def _documents(docs_root: Path) -> dict[str, str]:
    return {
        path.stem: path.read_text(encoding="utf-8-sig") for path in sorted(docs_root.glob("*.md"))
    }


async def _reference_rows(session: AsyncSession, sql: str) -> list[list[str]] | None:
    guard = validate_sql(sql)
    if isinstance(guard, Refusal):
        return None
    try:
        result = await run_readonly(session, sql)
    except QueryError:
        return None
    if isinstance(result, Refusal):
        return None
    return [[str(value) for value in row] for row in result.rows]


async def run_all(
    golden_path: Path,
    fixtures: Path,
    docs_root: Path,
    *,
    faults: bool = False,
) -> list[QuestionScore]:
    questions = load_golden(golden_path)
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    store = QdrantLocalStore(":memory:", COLLECTION, DIM)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            await _seed(session, fixtures)
            await index_documents(store, _budgeted(FakeProvider()), _documents(docs_root))
            scores: list[QuestionScore] = []
            for record in questions:
                reference = (
                    await _reference_rows(session, record.reference_sql)
                    if record.reference_sql
                    else None
                )
                provider = ScriptedEvalProvider(record, FAULTS.get(record.id) if faults else None)
                deps = GraphDeps(
                    provider=_budgeted(provider),
                    session=session,
                    store=store,
                    reports_path="reports",
                )
                run = await run_agent(
                    deps,
                    MemorySaver(),
                    AgentState(run_id=record.id, question=record.question),
                )
                scores.append(score_question(record, run.state, reference))
            return scores
    finally:
        store.close()
        await engine.dispose()
