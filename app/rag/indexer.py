"""Index documents: chunk, embed through the budgeted provider, then write.

Embeddings are computed in full before anything is written, so a budget cap hit
leaves the store untouched.
"""

from __future__ import annotations

from app.llm.budget import BudgetedProvider, BudgetExceeded
from app.rag.chunker import chunk_document
from app.rag.schemas import Chunk, IndexResult
from app.rag.store import VectorStore

EMBED_BATCH = 16


async def index_documents(
    store: VectorStore,
    provider: BudgetedProvider,
    documents: dict[str, str],
) -> IndexResult:
    chunks: list[Chunk] = []
    for slug, text in documents.items():
        chunks.extend(chunk_document(text, slug))

    if not chunks:
        return IndexResult(documents=len(documents), chunks=0)

    try:
        vectors = await _embed_all(provider, chunks)
    except BudgetExceeded as error:
        return IndexResult(
            documents=len(documents),
            chunks=len(chunks),
            status="refused",
            error=str(error),
        )

    written = 0
    skipped = 0
    stale = 0
    for slug in documents:
        doc_chunks = [chunk for chunk in chunks if chunk.document == slug]
        doc_vectors = [
            vector for chunk, vector in zip(chunks, vectors, strict=True) if chunk.document == slug
        ]
        new_ids = {chunk.chunk_id for chunk in doc_chunks}
        stale_ids = sorted(store.ids_for_document(slug) - new_ids)
        if stale_ids:
            stale += store.delete(stale_ids)
        stats = store.upsert(doc_chunks, doc_vectors)
        written += stats.written
        skipped += stats.skipped

    return IndexResult(
        documents=len(documents),
        chunks=len(chunks),
        written=written,
        skipped=skipped,
        stale_removed=stale,
    )


async def _embed_all(provider: BudgetedProvider, chunks: list[Chunk]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start : start + EMBED_BATCH]
        vectors.extend(await provider.embed([chunk.text for chunk in batch]))
    return vectors
