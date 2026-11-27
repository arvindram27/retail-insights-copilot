"""Indexing tests: counts, idempotency, stale removal and budget accounting."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider
from app.rag.indexer import index_documents
from app.rag.store import QdrantLocalStore

DIM = 16
COLLECTION = "methodology"
FIRST = "# A\n\nalpha\n"
SECOND = "# A\n\nalpha\n\n# B\n\nbeta\n"


def _budgeted(caps: int = 100000) -> tuple[BudgetedProvider, BudgetBank]:
    bank = BudgetBank(
        BudgetLimits(
            max_tokens_per_run=caps,
            max_cost_usd_per_run=Decimal("1"),
            max_tokens_per_day=1000000,
            max_cost_usd_per_day=Decimal("10"),
        ),
        PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002")),
    )
    return BudgetedProvider(FakeProvider(), bank, max_output_tokens=1024), bank


@pytest.fixture
def store(tmp_path: Path) -> Iterator[QdrantLocalStore]:
    local = QdrantLocalStore(tmp_path / "store", COLLECTION, DIM)
    try:
        yield local
    finally:
        local.close()


async def test_index_writes_all_chunks(store: QdrantLocalStore) -> None:
    provider, _ = _budgeted()

    result = await index_documents(store, provider, {"doc": FIRST})

    assert result.status == "indexed"
    assert result.chunks == 1
    assert result.written == 1
    assert store.count() == 1


async def test_second_index_skips_everything(store: QdrantLocalStore) -> None:
    provider, _ = _budgeted()
    await index_documents(store, provider, {"doc": FIRST})

    again = await index_documents(store, provider, {"doc": FIRST})

    assert again.written == 0
    assert again.skipped == 1
    assert store.count() == 1


async def test_changed_document_writes_only_new_chunks(store: QdrantLocalStore) -> None:
    provider, _ = _budgeted()
    await index_documents(store, provider, {"doc": FIRST})

    changed = await index_documents(store, provider, {"doc": SECOND})

    assert changed.written == 1
    assert changed.skipped == 1
    assert store.count() == 2


async def test_stale_chunks_are_removed(store: QdrantLocalStore) -> None:
    provider, _ = _budgeted()
    await index_documents(store, provider, {"doc": SECOND})

    shrunk = await index_documents(store, provider, {"doc": FIRST})

    assert shrunk.stale_removed == 1
    assert store.count() == 1


async def test_cap_hit_leaves_the_store_untouched(store: QdrantLocalStore) -> None:
    provider, _ = _budgeted(caps=0)

    result = await index_documents(store, provider, {"doc": FIRST})

    assert result.status == "refused"
    assert result.error is not None
    assert store.count() == 0


async def test_embedding_usage_is_recorded(store: QdrantLocalStore) -> None:
    provider, bank = _budgeted()

    await index_documents(store, provider, {"doc": FIRST})

    assert bank.snapshot()["run_tokens"] > 0


async def test_more_than_one_embed_batch_is_indexed(store: QdrantLocalStore) -> None:
    provider, _ = _budgeted()
    document = "\n\n".join(f"# Section {index}\n\nbody {index}" for index in range(20))

    result = await index_documents(store, provider, {"doc": document})

    assert result.chunks == 20
    assert result.written == 20
    assert store.count() == 20
