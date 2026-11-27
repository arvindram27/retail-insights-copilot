"""Qdrant local store tests: upsert, idempotency, deletion, search, lifecycle."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from app.rag.schemas import Chunk
from app.rag.store import QdrantLocalStore

DIM = 16
COLLECTION = "methodology"


def _chunk(text: str, name: str = "default") -> Chunk:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}|{digest}"))
    return Chunk(
        chunk_id=chunk_id,
        document="doc",
        heading="Heading",
        position=0,
        text=text,
        content_hash=digest,
        char_count=len(text),
    )


def _vector(index: int) -> list[float]:
    vector = [0.0] * DIM
    vector[index] = 1.0
    return vector


@pytest.fixture
def store(tmp_path: Path) -> Iterator[QdrantLocalStore]:
    local = QdrantLocalStore(tmp_path / "store", COLLECTION, DIM)
    try:
        yield local
    finally:
        local.close()


def test_upsert_then_count(store: QdrantLocalStore) -> None:
    store.upsert([_chunk("alpha")], [_vector(0)])

    assert store.count() == 1


def test_upsert_same_hash_is_skipped(store: QdrantLocalStore) -> None:
    chunk = _chunk("alpha")

    stats = store.upsert([chunk], [_vector(0)])
    again = store.upsert([chunk], [_vector(0)])

    assert stats.written == 1
    assert again.written == 0
    assert again.skipped == 1
    assert store.count() == 1


def test_upsert_changed_hash_is_written(store: QdrantLocalStore) -> None:
    chunk = _chunk("alpha")
    store.upsert([chunk], [_vector(0)])

    changed_text = "beta"
    changed = chunk.model_copy(
        update={
            "text": changed_text,
            "content_hash": hashlib.sha256(changed_text.encode("utf-8")).hexdigest(),
        }
    )
    stats = store.upsert([changed], [_vector(1)])

    assert stats.written == 1
    assert store.count() == 1


def test_ids_for_document_and_delete(store: QdrantLocalStore) -> None:
    chunk = _chunk("alpha")
    store.upsert([chunk], [_vector(0)])

    assert store.ids_for_document("doc") == {chunk.chunk_id}
    assert store.delete([chunk.chunk_id]) == 1
    assert store.count() == 0


def test_search_orders_by_score(store: QdrantLocalStore) -> None:
    first = _chunk("alpha", "a")
    second = _chunk("beta", "b")
    store.upsert([first, second], [_vector(0), _vector(1)])

    results = store.search(_vector(0), 2)

    assert results[0].chunk.chunk_id == first.chunk_id
    assert results[0].score == pytest.approx(1.0, abs=1e-6)


def test_close_releases_the_folder(tmp_path: Path) -> None:
    path = tmp_path / "store"
    first = QdrantLocalStore(path, COLLECTION, DIM)
    first.upsert([_chunk("alpha")], [_vector(0)])
    first.close()

    second = QdrantLocalStore(path, COLLECTION, DIM)
    try:
        assert second.count() == 1
    finally:
        second.close()


def test_vector_size_mismatch_raises(store: QdrantLocalStore) -> None:
    with pytest.raises(ValueError, match="does not match"):
        store.upsert([_chunk("alpha")], [[0.0] * (DIM // 2)])
