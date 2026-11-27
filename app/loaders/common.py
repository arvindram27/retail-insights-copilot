"""Shared helpers for the loaders: CSV reading, hashing and row rejection."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pydantic import BaseModel

HASH_CHUNK = 1024 * 1024


class RejectedRow(BaseModel):
    """One bad row with the reason it could not be loaded."""

    row_number: int
    reason: str


class LoaderError(Exception):
    """The file cannot be loaded at all (empty, bad header, unreadable)."""


def read_text_lines(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (line number, text) using a BOM-tolerant UTF-8 read."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for number, line in enumerate(handle, start=1):
            yield number, line.rstrip("\r\n")


def iter_csv(path: Path, header: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield (line number, row) for a CSV whose header contains exactly these columns."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        actual = tuple(reader.fieldnames or ())
        if len(actual) != len(header) or set(actual) != set(header):
            raise LoaderError(f"unexpected header: {actual!r}")
        for number, row in enumerate(reader, start=2):
            yield number, {key: (value or "") for key, value in row.items()}


def file_sha256(path: Path) -> str:
    """Hash raw bytes in 1 MB chunks, never loading the whole file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalised_sha256(path: Path) -> str:
    """Hash after CRLF to LF, so a CRLF checkout hashes the same as the index."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def message_id(source: str, *hashes: str) -> str:
    """Return sha256 of the source plus the file hashes, in the given order."""
    digest = hashlib.sha256(source.encode("utf-8"))
    for value in hashes:
        digest.update(b":")
        digest.update(value.encode("utf-8"))
    return digest.hexdigest()


def optional_text(value: str | None) -> str | None:
    text = (value or "").strip()
    return text or None


def optional_int(value: str | None, *, field: str) -> int | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        number = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"{field} is not a number") from error
    if number != number.to_integral_value():
        raise ValueError(f"{field} is not a whole number")
    return int(number)
