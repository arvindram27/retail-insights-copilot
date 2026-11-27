"""Census MRTS parser and loader tests. Fixtures are synthetic."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from app.loaders import census
from app.loaders.common import RejectedRow
from app.loaders.loader import load_census
from app.loaders.schemas import CensusRow
from sqlalchemy.ext.asyncio import AsyncSession

FIXTURES = Path(__file__).parent / "fixtures" / "census"
MRTS = FIXTURES / "mrts.csv"
LOADED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _rows() -> list[CensusRow]:
    items = census.parse_census(MRTS, LOADED_AT)
    return [item for item in items if isinstance(item, CensusRow)]


def test_numeric_value_is_a_decimal() -> None:
    rows = _rows()

    january = next(row for row in rows if row.period == date(2024, 1, 1))

    assert january.value_usd_millions == Decimal("1234.5")


def test_suppressed_flag_becomes_null_with_error_data() -> None:
    rows = _rows()

    february = next(row for row in rows if row.period == date(2024, 2, 1))

    assert february.value_usd_millions is None
    assert february.error_data == "(S)"


def test_disclosure_flag_becomes_null_with_error_data() -> None:
    rows = _rows()

    march = next(row for row in rows if row.period == date(2024, 3, 1))

    assert march.value_usd_millions is None
    assert march.error_data == "D"


def test_period_is_the_first_of_the_month() -> None:
    rows = _rows()

    assert rows[0].period == date(2024, 1, 1)


def test_seasonally_adj_is_a_boolean() -> None:
    rows = _rows()

    assert rows[0].seasonally_adj is True
    assert rows[2].seasonally_adj is False


def test_bad_rows_are_rejected() -> None:
    items = list(census.parse_census(MRTS, LOADED_AT))
    rejects = [item for item in items if isinstance(item, RejectedRow)]

    assert {reject.reason for reject in rejects} == {
        "bad period: 2024-13",
        "bad seasonally_adj: maybe",
    }


async def test_load_counts(session: AsyncSession) -> None:
    result = await load_census(session, MRTS, LOADED_AT)

    assert result.rows_in == 6
    assert result.rows_loaded == 3
    assert result.rows_rejected == 3
    assert result.status == "partial"
