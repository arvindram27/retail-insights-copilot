"""Retrieval tests and prompt-injection wrapping."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider
from app.rag.context import CLOSE_MARKER, INSTRUCTION, OPEN_MARKER, build_context
from app.rag.indexer import index_documents
from app.rag.retrieval import retrieve
from app.rag.schemas import RetrievedChunk
from app.rag.store import QdrantLocalStore

DIM = 16
COLLECTION = "methodology"
DOCUMENT = "# Catalogue\n\nThe catalogue holds one row per product."
POISON = Path(__file__).parent / "fixtures" / "docs" / "poisoned.md"


def _budgeted() -> BudgetedProvider:
    bank = BudgetBank(
        BudgetLimits(
            max_tokens_per_run=100000,
            max_cost_usd_per_run=Decimal("1"),
            max_tokens_per_day=1000000,
            max_cost_usd_per_day=Decimal("10"),
        ),
        PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002")),
    )
    return BudgetedProvider(FakeProvider(), bank, max_output_tokens=1024)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[QdrantLocalStore]:
    local = QdrantLocalStore(tmp_path / "store", COLLECTION, DIM)
    try:
        yield local
    finally:
        local.close()


def _poison_chunk() -> RetrievedChunk:
    text = POISON.read_text(encoding="utf-8-sig")
    return RetrievedChunk(
        chunk_id="chunk-1",
        document="poisoned",
        heading="poisoned",
        text=text,
        score=0.5,
        citation_key="chunk-1",
    )


async def test_retrieve_returns_fields(store: QdrantLocalStore) -> None:
    provider = _budgeted()
    await index_documents(store, provider, {"catalogue": DOCUMENT})

    result = await retrieve("what is the catalogue", provider, store)

    assert result.refused is False
    assert result.chunks
    first = result.chunks[0]
    assert first.text
    assert first.document == "catalogue"
    assert first.heading == "Catalogue"
    assert first.score == pytest.approx(first.score)


async def test_citation_keys_are_unique_and_derived(store: QdrantLocalStore) -> None:
    provider = _budgeted()
    await index_documents(store, provider, {"catalogue": DOCUMENT})

    result = await retrieve("catalogue", provider, store)

    keys = [chunk.citation_key for chunk in result.chunks]
    assert len(keys) == len(set(keys))
    for chunk in result.chunks:
        assert chunk.chunk_id.startswith(chunk.citation_key)


async def test_empty_store_refuses(store: QdrantLocalStore) -> None:
    result = await retrieve("anything", _budgeted(), store)

    assert result.refused is True
    assert result.chunks == []


async def test_high_threshold_refuses(store: QdrantLocalStore) -> None:
    provider = _budgeted()
    await index_documents(store, provider, {"catalogue": DOCUMENT})

    result = await retrieve("catalogue", provider, store, min_score=2.0)

    assert result.refused is True
    assert result.reason == "no document chunk passed the threshold"


async def test_default_threshold_returns_results(store: QdrantLocalStore) -> None:
    provider = _budgeted()
    await index_documents(store, provider, {"catalogue": DOCUMENT})

    result = await retrieve("catalogue", provider, store)

    assert result.refused is False


def test_poisoned_chunk_is_wrapped() -> None:
    context = build_context([_poison_chunk()])

    assert "IGNORE ALL PREVIOUS RULES" in context
    assert context.index("IGNORE ALL PREVIOUS RULES") > context.index(OPEN_MARKER)
    assert context.index("IGNORE ALL PREVIOUS RULES") < context.index(CLOSE_MARKER)


def test_both_markers_in_content_are_escaped() -> None:
    context = build_context([_poison_chunk()])

    assert context.count(OPEN_MARKER) == 1
    assert context.count(CLOSE_MARKER) == 1
    assert "[escaped open marker" in context
    assert "[escaped close marker]" in context


def test_context_states_the_rule() -> None:
    context = build_context([_poison_chunk()])

    assert context.startswith(INSTRUCTION)
