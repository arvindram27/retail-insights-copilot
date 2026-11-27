"""Graph tests: nodes, routing, composition, grounding, citations and budget."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from app.agent import nodes
from app.agent.graph import ROUTES, GraphDeps, run_agent
from app.agent.prompts import classify_messages, compose_messages, plan_sql_messages
from app.agent.state import AgentState
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetExceeded, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider, prompt_key
from app.rag.schemas import Chunk
from app.rag.store import QdrantLocalStore
from app.sqlsafe.validator import ValidatedQuery, validate_sql
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.ext.asyncio import AsyncSession

DIM = 16
COLLECTION = "methodology"
SQL = "SELECT 1 AS one"


def _budgeted(caps: int = 100000) -> tuple[BudgetedProvider, FakeProvider]:
    fake = FakeProvider()
    bank = BudgetBank(
        BudgetLimits(
            max_tokens_per_run=caps,
            max_cost_usd_per_run=Decimal("1"),
            max_tokens_per_day=1000000,
            max_cost_usd_per_day=Decimal("10"),
        ),
        PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002")),
    )
    return BudgetedProvider(fake, bank, max_output_tokens=1024), fake


def _normalised(sql: str) -> str:
    result = validate_sql(sql)
    assert isinstance(result, ValidatedQuery)
    return result.sql


def _data_state() -> AgentState:
    return AgentState(
        run_id="r",
        question="q",
        path="data",
        sql=_normalised(SQL),
        rows=[["1"]],
        row_count=1,
    )


def _deps(provider: object, store: object = None, session: object = None) -> GraphDeps:
    return GraphDeps(provider=provider, session=session, store=store, reports_path="reports")


def test_routes_cover_four_paths() -> None:
    assert set(ROUTES) == {"data", "docs", "trend", "out_of_scope"}
    assert ROUTES["data"] == "plan_sql"


async def test_data_composition_uses_the_model() -> None:
    provider, fake = _budgeted()
    state = _data_state()
    _, evidence_text = nodes.data_evidence(state)
    fake.script(
        prompt_key(compose_messages("q", evidence_text)),
        {"answer": "The query returned 1 rows.", "citations": []},
    )

    update = await nodes.compose_node(state, deps=_deps(provider))

    assert update["status"] == "answered"
    assert update["answer"] == "The query returned 1 rows."
    assert update["evidence"][0].kind == "sql"


async def test_docs_composition_cites_chunks() -> None:
    provider, fake = _budgeted()
    state = AgentState(
        run_id="r",
        question="q",
        path="docs",
        chunks=[
            {"chunk_id": "c1", "document": "d", "heading": "h", "text": "text one"},
            {"chunk_id": "c2", "document": "d", "heading": "h2", "text": "text two"},
        ],
    )
    _, evidence_text = nodes.docs_evidence(state)
    fake.script(
        prompt_key(compose_messages("q", evidence_text)),
        {"answer": "Found two sections.", "citations": ["c1", "c2"]},
    )

    update = await nodes.compose_node(state, deps=_deps(provider))

    assert update["citations"] == ["c1", "c2"]
    assert [item.ref for item in update["evidence"]] == ["c1", "c2"]


async def test_missing_path_refuses() -> None:
    provider, _ = _budgeted()
    state = AgentState(run_id="r", question="q", path=None)

    update = await nodes.compose_node(state, deps=_deps(provider))

    assert update["status"] == "refused"


async def test_budget_refusal_ends_the_run() -> None:
    provider, _ = _budgeted(caps=0)

    result = await run_agent(_deps(provider), MemorySaver(), AgentState(run_id="r1", question="q"))

    assert result.state.status == "refused"
    assert "Budget" in str(result.state.answer)


async def test_out_of_scope_run_refuses() -> None:
    provider, fake = _budgeted()
    fake.script(prompt_key(classify_messages("write a poem")), {"path": "out_of_scope"})

    result = await run_agent(
        _deps(provider),
        MemorySaver(),
        AgentState(run_id="r2", question="write a poem"),
    )

    assert result.state.status == "refused"
    assert result.interrupted is False


async def test_whole_graph_refuses_ungrounded_number(session: AsyncSession) -> None:
    provider, fake = _budgeted()
    question = "how many"
    state = _data_state()
    fake.script(prompt_key(classify_messages(question)), {"path": "data"})
    fake.script(prompt_key(plan_sql_messages(question, nodes.SCHEMA_SUMMARY)), {"sql": SQL})
    _, evidence_text = nodes.data_evidence(state)
    fake.script(
        prompt_key(compose_messages(question, evidence_text)),
        {"answer": "The value is 999.", "citations": []},
    )

    result = await run_agent(
        _deps(provider, session=session),
        MemorySaver(),
        AgentState(run_id="r3", question=question),
    )

    assert result.state.status == "refused"
    assert "GROUNDING_ERROR" in str(result.state.refusal)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[QdrantLocalStore]:
    local = QdrantLocalStore(tmp_path / "store", COLLECTION, DIM)
    text = "The catalogue holds one row per product."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, digest)),
        document="data_dictionary",
        heading="Catalogue",
        position=0,
        text=text,
        content_hash=digest,
        char_count=len(text),
    )
    local.upsert([chunk], [[1.0] + [0.0] * (DIM - 1)])
    try:
        yield local
    finally:
        local.close()


async def test_whole_graph_refuses_unknown_citation(store: QdrantLocalStore) -> None:
    provider, fake = _budgeted()
    question = "what does the dictionary say"
    found = store.search([1.0] + [0.0] * (DIM - 1), 1)[0].chunk
    state = AgentState(
        run_id="r",
        question=question,
        path="docs",
        chunks=[
            {
                "chunk_id": found.chunk_id,
                "document": found.document,
                "heading": found.heading,
                "text": found.text,
            }
        ],
    )
    fake.script(prompt_key(classify_messages(question)), {"path": "docs"})
    _, evidence_text = nodes.docs_evidence(state)
    fake.script(
        prompt_key(compose_messages(question, evidence_text)),
        {"answer": "See the dictionary.", "citations": ["not-retrieved"]},
    )

    result = await run_agent(
        _deps(provider, store),
        MemorySaver(),
        AgentState(run_id="r4", question=question),
    )

    assert result.state.status == "refused"
    assert "CITATION_ERROR" in str(result.state.refusal)


async def test_budget_exceeded_in_compose_ends_the_run(session: AsyncSession) -> None:
    provider, fake = _budgeted()
    question = "how many"
    fake.script(prompt_key(classify_messages(question)), {"path": "data"})
    fake.script(prompt_key(plan_sql_messages(question, nodes.SCHEMA_SUMMARY)), {"sql": SQL})

    class _ComposeBudget:
        async def complete(self, messages, schema, *, timeout_s=None):
            if schema.__name__ == "ComposedAnswer":
                raise BudgetExceeded("compose_tokens", 1, 0)
            return await provider.complete(messages, schema, timeout_s=timeout_s)

        async def embed(self, texts):
            return await provider.embed(texts)

    result = await run_agent(
        _deps(_ComposeBudget(), session=session),
        MemorySaver(),
        AgentState(run_id="r5", question=question),
    )

    assert result.state.status == "refused"
    assert "compose_tokens" in str(result.state.answer)
