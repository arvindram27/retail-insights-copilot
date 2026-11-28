"""Capped live-check CLI. Console only; no file is written.

--dry-run uses a scripted fake provider and never touches the network.
--live refuses to run when LLM_PROVIDER is fake. Settings come from the normal
Settings loader; this module never reads or prints a key itself.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import httpx
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.api.app import create_app
from app.api.deps import utc_day
from app.core.config import Settings
from app.db.models import Base, BudgetLedger, Run
from app.llm.base import (
    Completion,
    LLMError,
    Message,
)
from app.llm.budget import budget_tokens
from app.llm.factory import build_provider
from app.sqlsafe.validator import Refusal, validate_sql

from eval.golden import GoldenQuestion, load_golden
from eval.harness import _seed
from eval.provider import ScriptedEvalProvider

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_CALLS = 13
MAX_INPUT_TOKENS = 1500
GOLDEN_IDS = ("q01", "q03", "q21")
PLUMBING = "plumbing check only; this is not an accuracy score"
SMOKE = GoldenQuestion(
    id="smoke",
    question="What is the capital of France?",
    expected_path="out_of_scope",
)


@dataclass
class CallRecord:
    estimated_input: int
    actual_input: int = 0
    actual_output: int = 0


class CallCounter:
    """Counts calls before they are made and enforces the input guard."""

    def __init__(self, max_calls: int, max_input_tokens: int = MAX_INPUT_TOKENS) -> None:
        self._max_calls = max_calls
        self._max_input_tokens = max_input_tokens
        self.records: list[CallRecord] = []
        self.last_error: str | None = None

    @property
    def count(self) -> int:
        return len(self.records)

    def admit(self, messages: Sequence[Message]) -> int:
        if self.count >= self._max_calls:
            self.last_error = "call limit"
            raise LLMError("call limit")
        estimated = sum(budget_tokens(message["content"]) for message in messages)
        if estimated > self._max_input_tokens:
            self.last_error = "input limit"
            raise LLMError("input limit")
        return estimated


class CountingProvider:
    """Wrap one provider, record usage and latency, keep the shared counter."""

    def __init__(self, counter: CallCounter, provider: object) -> None:
        self._counter = counter
        self._provider = provider

    async def complete[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        timeout_s: float | None = None,
    ) -> Completion[T]:
        record = CallRecord(estimated_input=self._counter.admit(messages))
        self._counter.records.append(record)
        try:
            result = await self._provider.complete(messages, schema, timeout_s=timeout_s)
        except LLMError as error:
            self._counter.last_error = str(error)
            raise
        record.actual_input = result.usage.input_tokens
        record.actual_output = result.usage.output_tokens
        return result

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        messages: list[Message] = [{"role": "user", "content": text} for text in texts]
        record = CallRecord(estimated_input=self._counter.admit(messages))
        self._counter.records.append(record)
        try:
            return await self._provider.embed(texts)
        except LLMError as error:
            self._counter.last_error = str(error)
            raise


def _questions() -> list[GoldenQuestion]:
    golden = {record.id: record for record in load_golden(PROJECT_ROOT / "eval" / "golden.jsonl")}
    missing = [question_id for question_id in GOLDEN_IDS if question_id not in golden]
    if missing:
        raise LLMError("missing golden question")
    return [SMOKE, *(golden[question_id] for question_id in GOLDEN_IDS)]


def _dry_run_settings(settings: Settings) -> Settings:
    """Give the offline run caps that cannot deny it; no key is involved."""
    return settings.model_copy(
        update={
            "budget_max_tokens_per_run": 100000,
            "budget_max_cost_usd_per_run": Decimal("1"),
            "budget_max_tokens_per_day": 1000000,
            "budget_max_cost_usd_per_day": Decimal("10"),
            "price_input_usd_per_1k": Decimal("0.001"),
            "price_output_usd_per_1k": Decimal("0.002"),
        }
    )


async def _ledger_totals(factory: async_sessionmaker[AsyncSession]) -> tuple[int, Decimal]:
    async with factory() as session:
        query = select(BudgetLedger).where(BudgetLedger.day == utc_day())
        row = (await session.execute(query)).scalar_one_or_none()
    if row is None:
        return 0, Decimal("0")
    return row.tokens, row.cost_usd


async def _guard_result(factory: async_sessionmaker[AsyncSession], run_id: str) -> str:
    async with factory() as session:
        run = await session.get(Run, run_id)
        sql = run.sql_text if run is not None else None
    if not sql:
        return "n/a"
    result = validate_sql(sql)
    return f"refused:{result.code}:{result.reason}" if isinstance(result, Refusal) else "accepted"


async def _ask_question(
    client: httpx.AsyncClient,
    app: object,
    factory: async_sessionmaker[AsyncSession],
    counter: CallCounter,
    record: GoldenQuestion,
    base_provider: object,
) -> bool:
    app.state.provider = CountingProvider(counter, base_provider)
    before = counter.count
    response = await client.post("/ask", json={"question": record.question})
    body = response.json()
    if response.status_code != 200 or "status" not in body:
        print(f"{record.id}: status=http_{response.status_code}")
        print("  error=http")
        return False
    calls = counter.records[before:]
    estimated = sum(call.estimated_input for call in calls)
    actual_input = sum(call.actual_input for call in calls)
    actual_output = sum(call.actual_output for call in calls)
    guard = await _guard_result(factory, str(body.get("run_id")))
    print(
        f"{record.id}: status={body.get('status')} calls={len(calls)} "
        f"est_in={estimated} in={actual_input} out={actual_output} "
        f"latency_ms={body.get('latency_ms')} guard={guard}"
    )
    if body.get("status") == "failed":
        print(f"  error={counter.last_error or 'failed'}")
        return False
    refusal = body.get("refusal") or {}
    if "budget exceeded" in str(refusal.get("reason", "")):
        print(f"  error={refusal.get('reason')}")
        return False
    return True


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            await _seed(session, PROJECT_ROOT / "tests" / "fixtures")
        app = create_app(settings=settings)
        app.state.engine = engine
        app.state.session_factory = factory
        app.state.checkpointer = MemorySaver()
        app.state.vector_store = None
        live_provider = build_provider(settings) if args.live else None
        counter = CallCounter(args.max_calls)
        before_tokens, before_cost = await _ledger_totals(factory)
        print(PLUMBING)
        print(f"mode={'live' if args.live else 'dry-run'} max_calls={args.max_calls}")
        print(f"ledger_before tokens={before_tokens} cost_usd={before_cost}")
        transport = httpx.ASGITransport(app=app)
        client = httpx.AsyncClient(transport=transport, base_url="http://live-check")
        try:
            for record in _questions():
                provider = (
                    live_provider if live_provider is not None else ScriptedEvalProvider(record)
                )
                if not await _ask_question(client, app, factory, counter, record, provider):
                    return 1
        finally:
            await client.aclose()
        after_tokens, after_cost = await _ledger_totals(factory)
        print(f"ledger_after tokens={after_tokens} cost_usd={after_cost}")
        print(f"total_calls={counter.count}")
        return 0
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.live_check")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    args = parser.parse_args(argv)
    current = settings if settings is not None else Settings()
    if args.live and current.llm_provider == "fake":
        print("live check refused: LLM_PROVIDER is fake; use --dry-run or configure a provider")
        return 1
    if args.max_calls < 1:
        print("live check refused: --max-calls must be at least 1")
        return 1
    active = _dry_run_settings(current) if args.dry_run else current
    active = active.model_copy(
        update={"llm_max_output_tokens": min(active.llm_max_output_tokens, 256)}
    )
    try:
        return asyncio.run(_run(args, active))
    except LLMError as error:
        print(f"error={error}")
        return 1
    except Exception as error:
        print(f"error={type(error).__name__}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
