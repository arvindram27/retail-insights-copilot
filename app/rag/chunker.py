"""Chunk a markdown document by heading, then by size.

Pure functions: no I/O and no model call.
"""

from __future__ import annotations

import hashlib
import re
import uuid

from app.rag.schemas import Chunk

MAX_CHARS = 800
OVERLAP_CHARS = 100

_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")


def chunk_document(
    text: str,
    document: str,
    *,
    max_chars: int = MAX_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[Chunk]:
    """Split one document into stable, heading-aware chunks."""
    chunks: list[Chunk] = []
    position = 0
    for heading, body in _sections(text):
        for piece in _split(body, max_chars, overlap):
            content = f"{heading}\n{piece}" if heading else piece
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            key = f"{document}|{heading}|{position}|{digest}"
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
                    document=document,
                    heading=heading,
                    position=position,
                    text=content,
                    content_hash=digest,
                    char_count=len(content),
                )
            )
            position += 1
    return chunks


def _sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs, split at markdown headings."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        if body:
            sections.append((heading, body))
        buffer = []

    for line in text.splitlines():
        match = _HEADING.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            heading = " > ".join(item[1] for item in stack)
            continue
        buffer.append(line)
    flush()
    return sections


def _split(body: str, max_chars: int, overlap: int) -> list[str]:
    """Split a body into pieces of at most max_chars, carrying an overlap."""
    body = body.strip()
    if not body:
        return []
    if len(body) <= max_chars:
        return [body]

    pieces: list[str] = []
    start = 0
    while start < len(body):
        end = min(start + max_chars, len(body))
        if end < len(body):
            cut = body.rfind(" ", start, end)
            if cut > start:
                end = cut
        piece = body[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(body):
            break
        start = max(end - overlap, start + 1)
    return pieces
