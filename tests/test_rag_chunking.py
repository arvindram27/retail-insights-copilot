"""Chunker tests: headings, size, overlap and stable identity."""

from __future__ import annotations

import hashlib

from app.rag.chunker import chunk_document

DOC = """# Data dictionary

The catalogue holds one row per product.

## census_sales

One row per series and period.
"""


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_document("", "doc") == []


def test_whitespace_only_returns_no_chunks() -> None:
    assert chunk_document("   \n\n  \t\n", "doc") == []


def test_single_section_produces_one_chunk() -> None:
    chunks = chunk_document("# Title\n\nBody text.", "doc")

    assert len(chunks) == 1
    assert chunks[0].heading == "Title"
    assert chunks[0].text.startswith("Title\n")


def test_multiple_headings_produce_multiple_chunks() -> None:
    assert len(chunk_document(DOC, "doc")) == 2


def test_nested_heading_path_is_joined() -> None:
    chunks = chunk_document("# Top\n\na\n\n## Sub\n\nb\n", "doc")

    assert chunks[1].heading == "Top > Sub"


def test_huge_paragraph_is_split() -> None:
    body = "word " * 400

    chunks = chunk_document("# H\n\n" + body, "doc")

    assert len(chunks) > 1
    assert all(chunk.char_count <= 900 for chunk in chunks)


def test_overlap_carries_text_between_pieces() -> None:
    body = " ".join(f"word{index}" for index in range(500))

    chunks = chunk_document("# H\n\n" + body, "doc")

    assert len(chunks) > 1
    assert chunks[0].text.split()[-1] in chunks[1].text


def test_ids_are_stable_across_runs() -> None:
    first = chunk_document(DOC, "doc")
    second = chunk_document(DOC, "doc")

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_ids_change_when_content_changes() -> None:
    first = chunk_document("# H\n\nalpha", "doc")
    second = chunk_document("# H\n\nbeta", "doc")

    assert first[0].chunk_id != second[0].chunk_id


def test_unicode_is_preserved() -> None:
    chunks = chunk_document("# Café\n\nnaïve — 日本語", "doc")

    assert "日本語" in chunks[0].text
    assert "Café" in chunks[0].text


def test_content_hash_matches_text() -> None:
    chunk = chunk_document("# H\n\nbody", "doc")[0]

    assert chunk.content_hash == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
