"""Documents path tests: retrieval into state and citation handling."""

from __future__ import annotations

import hashlib
import types
import uuid
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from app.agent import nodes
from app.agent.prompts import compose_messages
from app.agent.state import AgentState
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider, prompt_key
from app.rag.schemas import Chunk
from app.rag.store import QdrantLocalStore

DIM = 16
COLLECTION = "methodology"
TEXT = "The catalogue holds one row per product."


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


def _chunk() -> Chunk:
    digest = hashlib.sha256(TEXT.encode("utf-8")).hexdigest()
    return Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc|{digest}")),
        document="data_dictionary",
        heading="Catalogue",
        position=0,
        text=TEXT,
        content_hash=digest,
        char_count=len(TEXT),
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[QdrantLocalStore]:
    local = QdrantLocalStore(tmp_path / "store", COLLECTION, DIM)
    chunk = _chunk()
    local.upsert([chunk], [[1.0] + [0.0] * (DIM - 1)])
    try:
        yield local
    finally:
        local.close()


async def test_retrieval_fills_chunks(store: QdrantLocalStore) -> None:
    provider, _ = _provider()
    deps = types.SimpleNamespace(provider=provider, store=store, top_k=5, min_score=-1.0)

    update = await nodes.retrieve_docs_node(
        AgentState(run_id="r", question="catalogue"),
        deps=deps,
    )

    assert update["chunks"][0]["document"] == "data_dictionary"


async def test_missing_store_refuses() -> None:
    deps = types.SimpleNamespace(provider=_provider(), store=None, top_k=5, min_score=-1.0)

    update = await nodes.retrieve_docs_node(
        AgentState(run_id="r", question="catalogue"),
        deps=deps,
    )

    assert update["status"] == "refused"


async def test_empty_store_refuses(tmp_path: Path) -> None:
    empty = QdrantLocalStore(tmp_path / "empty", COLLECTION, DIM)
    try:
        provider, _ = _provider()
        deps = types.SimpleNamespace(provider=provider, store=empty, top_k=5, min_score=-1.0)
        update = await nodes.retrieve_docs_node(
            AgentState(run_id="r", question="catalogue"),
            deps=deps,
        )
    finally:
        empty.close()

    assert update["status"] == "refused"


async def test_compose_cites_only_retrieved_chunks() -> None:
    provider, fake = _provider()
    chunk = _chunk()
    state = AgentState(
        run_id="r",
        question="q",
        path="docs",
        chunks=[
            {
                "chunk_id": chunk.chunk_id,
                "document": chunk.document,
                "heading": chunk.heading,
                "text": chunk.text,
            }
        ],
    )
    _, evidence_text = nodes.docs_evidence(state)
    fake.script(
        prompt_key(compose_messages("q", evidence_text)),
        {"answer": "One section.", "citations": [chunk.chunk_id]},
    )

    update = await nodes.compose_node(state, deps=types.SimpleNamespace(provider=provider))

    assert update["status"] == "answered"
    assert update["citations"] == [chunk.chunk_id]
