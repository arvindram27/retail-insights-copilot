"""Open Food Facts parser and loader tests. Fixtures are synthetic."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from app.loaders import openfoodfacts
from app.loaders.common import RejectedRow
from app.loaders.loader import load_off_products
from app.loaders.schemas import OffProductRow
from sqlalchemy.ext.asyncio import AsyncSession

FIXTURES = Path(__file__).parent / "fixtures" / "openfoodfacts"
PRODUCTS = FIXTURES / "products.jsonl"
FETCHED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _rows() -> list[OffProductRow]:
    items = openfoodfacts.parse_off_products(PRODUCTS, FETCHED_AT)
    return [item for item in items if isinstance(item, OffProductRow)]


def test_leading_zero_barcode_is_preserved() -> None:
    rows = _rows()

    assert rows[0].barcode == "0001234567890"


def test_missing_fields_are_none() -> None:
    rows = _rows()

    crackers = next(row for row in rows if row.barcode == "0007654321098")

    assert crackers.name == "Sample Crackers"
    assert crackers.brands is None
    assert crackers.categories is None
    assert crackers.nutriscore is None


def test_invalid_nutriscore_is_rejected() -> None:
    items = list(openfoodfacts.parse_off_products(PRODUCTS, FETCHED_AT))
    rejects = [item for item in items if isinstance(item, RejectedRow)]

    assert "invalid nutriscore: z" in {reject.reason for reject in rejects}


def test_non_digit_barcode_is_rejected() -> None:
    items = list(openfoodfacts.parse_off_products(PRODUCTS, FETCHED_AT))
    rejects = [item for item in items if isinstance(item, RejectedRow)]

    assert "barcode is not numeric: ABC123" in {reject.reason for reject in rejects}


async def test_load_counts(session: AsyncSession) -> None:
    result = await load_off_products(session, PRODUCTS, FETCHED_AT)

    assert result.rows_in == 4
    assert result.rows_loaded == 2
    assert result.rows_rejected == 2
    assert result.status == "partial"
