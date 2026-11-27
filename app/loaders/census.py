"""Parser for synthetic Census MRTS rows.

The real flag markers are VERIFY AT P12. Fixtures are synthetic.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from app.loaders.common import RejectedRow, iter_csv, optional_text
from app.loaders.schemas import CensusRow

CENSUS_HEADER = (
    "series_code",
    "category",
    "time_slot_id",
    "seasonally_adj",
    "cell_value",
    "error_data",
)


def _month(text: str) -> date:
    year, separator, month = text.strip().partition("-")
    if not separator:
        raise ValueError("period is not YYYY-MM")
    return date(int(year), int(month), 1)


def parse_census(path: Path, loaded_at: datetime) -> Iterator[CensusRow | RejectedRow]:
    for number, row in iter_csv(path, CENSUS_HEADER):
        try:
            period = _month(row["time_slot_id"])
        except ValueError:
            yield RejectedRow(row_number=number, reason=f"bad period: {row['time_slot_id']}")
            continue
        adjusted_raw = row["seasonally_adj"].strip().lower()
        if adjusted_raw not in ("yes", "no"):
            yield RejectedRow(
                row_number=number,
                reason=f"bad seasonally_adj: {row['seasonally_adj']}",
            )
            continue
        raw_value = row["cell_value"].strip()
        error_data = optional_text(row["error_data"])
        value: Decimal | None = None
        if raw_value:
            try:
                value = Decimal(raw_value.replace(",", ""))
            except InvalidOperation:
                error_data = error_data or raw_value
        if value is None and error_data is None:
            yield RejectedRow(row_number=number, reason="no value and no error flag")
            continue
        yield CensusRow(
            series_code=row["series_code"].strip(),
            period=period,
            seasonally_adj=adjusted_raw == "yes",
            category=optional_text(row["category"]),
            value_usd_millions=value,
            error_data=error_data,
            loaded_at=loaded_at,
        )
