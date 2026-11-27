"""Vector store interface and the Qdrant local-mode implementation.

Local mode is an embedded store: no server and no network. It holds a file
lock on its folder, so every store is closed in a finally block.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient, models

from app.rag.schemas import Chunk, ScoredChunk, UpsertStats

DISTANCE = models.Distance.COSINE
SCROLL_LIMIT = 256


class VectorStore(Protocol):
    """What the indexer and retrieval need from any store implementation."""

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> UpsertStats: ...

    def ids_for_document(self, document: str) -> set[str]: ...

    def delete(self, ids: Sequence[str]) -> int: ...

    def search(self, vector: Sequence[float], limit: int) -> list[ScoredChunk]: ...

    def count(self) -> int: ...

    def close(self) -> None: ...


def _payload(chunk: Chunk) -> dict[str, object]:
    return {
        "document": chunk.document,
        "heading": chunk.heading,
        "position": chunk.position,
        "text": chunk.text,
        "content_hash": chunk.content_hash,
        "char_count": chunk.char_count,
    }


class QdrantLocalStore:
    """Embedded Qdrant store, one client per path per process."""

    def __init__(self, path: Path | str, collection: str, vector_size: int) -> None:
        self._collection = collection
        self._vector_size = vector_size
        self._client = QdrantClient(path=str(path))
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        names = {item.name for item in self._client.get_collections().collections}
        if self._collection not in names:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(size=self._vector_size, distance=DISTANCE),
            )

    def _check_vector(self, vector: Sequence[float]) -> None:
        if len(vector) != self._vector_size:
            raise ValueError(
                f"vector size {len(vector)} does not match collection size {self._vector_size}"
            )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> UpsertStats:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        for vector in vectors:
            self._check_vector(vector)
        existing = self._retrieve([chunk.chunk_id for chunk in chunks])
        stats = UpsertStats()
        points: list[models.PointStruct] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            current = existing.get(chunk.chunk_id)
            if current is not None and current.get("content_hash") == chunk.content_hash:
                stats.skipped += 1
                continue
            points.append(
                models.PointStruct(id=chunk.chunk_id, vector=list(vector), payload=_payload(chunk))
            )
        if points:
            self._client.upsert(collection_name=self._collection, points=points, wait=True)
            stats.written = len(points)
        return stats

    def _retrieve(self, ids: Sequence[str]) -> dict[str, dict[str, object]]:
        if not ids:
            return {}
        records = self._client.retrieve(
            collection_name=self._collection,
            ids=list(ids),
            with_payload=True,
            with_vectors=False,
        )
        return {str(record.id): dict(record.payload or {}) for record in records}

    def ids_for_document(self, document: str) -> set[str]:
        found: set[str] = set()
        offset: object = None
        while True:
            records, offset = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document",
                            match=models.MatchValue(value=document),
                        )
                    ]
                ),
                limit=SCROLL_LIMIT,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            found.update(str(record.id) for record in records)
            if offset is None:
                break
        return found

    def delete(self, ids: Sequence[str]) -> int:
        if not ids:
            return 0
        self._client.delete(
            collection_name=self._collection,
            points_selector=models.PointIdsList(points=list(ids)),
            wait=True,
        )
        return len(ids)

    def search(self, vector: Sequence[float], limit: int) -> list[ScoredChunk]:
        self._check_vector(vector)
        response = self._client.query_points(
            collection_name=self._collection,
            query=list(vector),
            limit=limit,
            with_payload=True,
        )
        results: list[ScoredChunk] = []
        for point in response.points:
            payload = dict(point.payload or {})
            chunk = Chunk(
                chunk_id=str(point.id),
                document=str(payload.get("document", "")),
                heading=str(payload.get("heading", "")),
                position=int(payload.get("position", 0)),
                text=str(payload.get("text", "")),
                content_hash=str(payload.get("content_hash", "")),
                char_count=int(payload.get("char_count", 0)),
            )
            results.append(ScoredChunk(chunk=chunk, score=float(point.score)))
        return results

    def count(self) -> int:
        return int(self._client.count(collection_name=self._collection, exact=True).count)

    def close(self) -> None:
        self._client.close()
