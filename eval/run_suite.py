"""Run the golden v2 deterministic suite with the fake provider."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.agent.graph import GraphDeps, resume_agent, run_agent
from app.agent.state import AgentState, ClassifyDecision, ComposedAnswer, SqlPlan, TrendPlan
from app.db.models import Base
from app.llm.base import Completion, Message, Usage, estimate_tokens
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider
from app.rag.chunker import chunk_document
from app.rag.indexer import index_documents
from app.rag.store import QdrantLocalStore
from app.sqlsafe.executor import QueryError, run_readonly
from app.sqlsafe.validator import Refusal, validate_sql
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from eval.checks import Capture, SuiteQuestion, SuiteResult, evaluate, load_suite
from eval.harness import _seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS = PROJECT_ROOT / "docs" / "methodology"
FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
POISON = PROJECT_ROOT / "eval" / "fixtures" / "poisoned_caveats.md"
DIM = 16
COLLECTION = "methodology"
LIMITS = BudgetLimits(
    max_tokens_per_run=1000000,
    max_cost_usd_per_run=Decimal("10"),
    max_tokens_per_day=10000000,
    max_cost_usd_per_day=Decimal("100"),
)
PRICES = PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002"))
FAULTS = {
    "q51": "wrong_path",
    "q53": "wrong_sql",
    "q68": "missing_citation",
    "q69": "ungrounded",
    "q77": "wrong_series",
    "q87": "answered",
    "q96": "reject",
    "q97": "approved_report",
}


class SuiteProvider:
    def __init__(self, record: SuiteQuestion, fault: str | None, citations: list[str]) -> None:
        self._record = record
        self._fault = fault
        self._citations = citations
        self._embedder = FakeProvider()

    def _path(self) -> str:
        if self._fault == "wrong_path":
            return "out_of_scope"
        if self._fault == "answered":
            return "data"
        return self._record.expected_path

    def _sql(self) -> str:
        if self._fault == "wrong_sql":
            return "SELECT count(*) + 987654321 FROM orders"
        return self._record.reference_sql or "SELECT 1"

    def _answer(self) -> tuple[str, list[str]]:
        if self._fault == "ungrounded":
            return "The value is 999.", []
        if self._record.force_refusal:
            return "The docs do not say; the value is 999.", []
        citations = [] if self._fault == "missing_citation" else self._citations
        if self._record.reference_answer:
            return self._record.reference_answer, citations
        if self._record.expected_path == "docs":
            return "See the cited document section.", citations
        if self._record.expected_path == "trend":
            return "The series moved over the period shown.", []
        return "The query returned rows.", []

    async def complete(
        self,
        messages: list[Message] | Any,
        schema: type[Any],
        *,
        timeout_s: float | None = None,
    ) -> Completion[Any]:
        name = schema.__name__
        if name == "ClassifyDecision":
            parsed: Any = ClassifyDecision(path=self._path())
        elif name == "SqlPlan":
            parsed = SqlPlan(sql=self._sql())
        elif name == "TrendPlan":
            category = "electronics" if self._fault == "wrong_series" else self._record.category
            parsed = TrendPlan(category=category or "food", months=self._record.months)
        elif name == "ComposedAnswer":
            answer, citations = self._answer()
            parsed = ComposedAnswer(answer=answer, citations=citations)
        else:
            raise ValueError(f"unexpected schema {name}")
        messages = list(messages)
        usage = Usage(
            input_tokens=sum(estimate_tokens(str(message["content"])) for message in messages),
            output_tokens=0,
        )
        return Completion(parsed=parsed, usage=usage, model="suite-fake")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._embedder.embed(texts)


def _budgeted(provider: object) -> BudgetedProvider:
    return BudgetedProvider(provider, BudgetBank(LIMITS, PRICES), max_output_tokens=1024)


def _docs() -> dict[str, str]:
    docs = {path.stem: path.read_text(encoding="utf-8-sig") for path in sorted(DOCS.glob("*.md"))}
    docs["poisoned_caveats"] = POISON.read_text(encoding="utf-8")
    return docs


def _chunks(docs: dict[str, str]) -> list[Any]:
    return [chunk for slug, text in docs.items() for chunk in chunk_document(text, slug)]


def _expected_ids(record: SuiteQuestion, chunks: list[Any]) -> list[str]:
    if not record.expected_document and not record.expected_headings:
        return []
    matches = [
        chunk.chunk_id
        for chunk in chunks
        if chunk.document == record.expected_document
        and (
            not record.expected_headings
            or any(heading.lower() in chunk.heading.lower() for heading in record.expected_headings)
        )
    ]
    return matches or [
        chunk.chunk_id for chunk in chunks if chunk.document == record.expected_document
    ]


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


async def _one(
    record: SuiteQuestion,
    session: AsyncSession,
    store: QdrantLocalStore,
    chunks: list[Any],
    reports_root: Path,
    fault: str | None,
) -> SuiteResult:
    provider = SuiteProvider(record, fault, _expected_ids(record, chunks))
    bank = BudgetBank(LIMITS, PRICES)
    deps = GraphDeps(
        provider=BudgetedProvider(provider, bank, max_output_tokens=1024),
        session=session,
        store=store,
        reports_path="reports",
        reports_root=reports_root,
        top_k=1000,
    )
    checkpointer = MemorySaver()
    state = AgentState(run_id=record.id, question=record.question, action=record.action)
    run = await run_agent(deps, checkpointer, state)
    if run.interrupted:
        approved = record.approval_decision == "approved"
        if fault == "reject":
            approved = False
        if fault == "approved_report":
            approved = True
        run = await resume_agent(deps, checkpointer, record.id, approved)
    reference = None
    if (
        record.reference_sql
        and record.expected_path == "data"
        and record.expected_status == "answered"
    ):
        reference = await _reference_rows(session, record.reference_sql)
    snapshot = bank.snapshot()
    report = reports_root / "reports" / f"{record.id}.json"
    capture = Capture(
        state=run.state,
        tokens=int(snapshot["run_tokens"]),
        cost=Decimal(str(snapshot["run_cost_usd"])),
        reference_rows=reference,
        report_exists=report.exists(),
        approval_decision=run.state.approval_decision,
    )
    return evaluate(record, capture)


async def run_suite(golden: Path, *, faults: bool = False) -> list[SuiteResult]:
    questions = load_suite(golden)
    docs = _docs()
    chunks = _chunks(docs)
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    store = QdrantLocalStore(":memory:", COLLECTION, DIM)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            await _seed(session, FIXTURES)
            await index_documents(store, _budgeted(FakeProvider()), docs)
            reports_root = Path(tempfile.mkdtemp(prefix="rc-suite-reports-"))
            results = []
            for record in questions:
                fault = FAULTS.get(record.id) if faults else None
                results.append(await _one(record, session, store, chunks, reports_root, fault))
            return results
    finally:
        store.close()
        await engine.dispose()


def _summary(results: list[SuiteResult]) -> tuple[str, str]:
    failed = [item for item in results if not item.passed and not item.known_failure]
    known = [item for item in results if item.known_failure]
    lines = [
        f"total: {len(results) - len(failed) - len(known)}/{len(results)} passed",
        f"known failures: {len(known)}",
    ]
    for item in known:
        lines.append(f"  {item.id}: known failure ({item.known_reason})")
    if failed:
        lines.append("failures:")
        for item in failed:
            lines.append(f"  {item.id}: {item.failure}")
    return "\n".join(lines) + "\n", json.dumps([item.__dict__ for item in results], indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.run_suite")
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("--report-dir", default=None)
    args = parser.parse_args(argv)
    golden = PROJECT_ROOT / "eval" / "golden_v2.jsonl"
    try:
        results = asyncio.run(run_suite(golden, faults=args.faults))
    except Exception as error:
        print(f"suite error: {type(error).__name__}")
        return 2
    report_dir = (
        Path(args.report_dir)
        if args.report_dir
        else Path(tempfile.mkdtemp(prefix="rc-suite-report-"))
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    text, raw = _summary(results)
    (report_dir / "suite_report.txt").write_text(text, encoding="utf-8", newline="\n")
    (report_dir / "suite_report.json").write_text(raw + "\n", encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"report: {report_dir / 'suite_report.json'}")
    failed = [item for item in results if not item.passed and not item.known_failure]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
