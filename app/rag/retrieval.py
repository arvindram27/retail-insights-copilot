"""Retrieve document chunks for a question.

Scores come from the configured store; with the fake provider they carry no
meaning, so the default threshold filters nothing and quality is measured later.
"""

from __future__ import annotations

from app.llm.budget import BudgetedProvider
from app.rag.schemas import RetrievalResult, RetrievedChunk
from app.rag.store import VectorStore

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = -1.0
CITATION_PREFIX = 12


async def retrieve(
    question: str,
    provider: BudgetedProvider,
    store: VectorStore,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> RetrievalResult:
    vectors = await provider.embed([question])
    if not vectors:
        return RetrievalResult(refused=True, reason="the provider returned no embedding")

    scored = store.search(vectors[0], top_k * 2)
    kept = [item for item in scored if item.score >= min_score][:top_k]
    if not kept:
        return RetrievalResult(refused=True, reason="no document chunk passed the threshold")

    return RetrievalResult(
        chunks=[
            RetrievedChunk(
                chunk_id=item.chunk.chunk_id,
                document=item.chunk.document,
                heading=item.chunk.heading,
                text=item.chunk.text,
                score=item.score,
                citation_key=item.chunk.chunk_id[:CITATION_PREFIX],
            )
            for item in kept
        ]
    )
