"""Parser for synthetic Open Food Facts product records (JSON Lines).

The real API field names are VERIFY AT P10. Fixtures are synthetic.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from app.loaders.common import RejectedRow, read_text_lines
from app.loaders.schemas import OffProductRow

VALID_GRADES = ("a", "b", "c", "d", "e")


def _joined(value: object) -> str | None:
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ", ".join(parts) or None
    if isinstance(value, str):
        return value.strip() or None
    return None


def parse_off_products(
    path: Path,
    fetched_at: datetime,
) -> Iterator[OffProductRow | RejectedRow]:
    for number, line in read_text_lines(path):
        text = line.strip()
        if not text:
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError:
            yield RejectedRow(row_number=number, reason="record is not valid json")
            continue
        if not isinstance(record, dict):
            yield RejectedRow(row_number=number, reason="record is not a json object")
            continue
        barcode = str(record.get("code") or "").strip()
        if not barcode.isdigit():
            yield RejectedRow(row_number=number, reason=f"barcode is not numeric: {barcode}")
            continue
        grade = str(record.get("nutriscore_grade") or "").strip().lower()
        if grade and grade not in VALID_GRADES:
            yield RejectedRow(row_number=number, reason=f"invalid nutriscore: {grade}")
            continue
        yield OffProductRow(
            barcode=barcode,
            name=_joined(record.get("product_name")),
            brands=_joined(record.get("brands")),
            categories=_joined(record.get("categories")),
            nutriscore=grade or None,
            ingredients_text=_joined(record.get("ingredients_text")),
            fetched_at=fetched_at,
        )
