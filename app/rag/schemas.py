"""Models shared by the documents path."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    document: str
    heading: str
    position: int
    text: str
    content_hash: str
    char_count: int


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class UpsertStats(BaseModel):
    written: int = 0
    skipped: int = 0


class IndexResult(BaseModel):
    documents: int
    chunks: int
    written: int = 0
    skipped: int = 0
    stale_removed: int = 0
    status: str = "indexed"
    error: str | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    document: str
    heading: str
    text: str
    score: float
    citation_key: str


class RetrievalResult(BaseModel):
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    refused: bool = False
    reason: str | None = None
