"""Idempotency, retry and encoding tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from app.db.models import IngestLog, Order
from app.loaders.loader import load_census, load_orders
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

FIXTURES = Path(__file__).parent / "fixtures"
ORDERS = FIXTURES / "instacart" / "orders.csv"
CENSUS = FIXTURES / "census" / "mrts.csv"
BAD_HEADER = FIXTURES / "bad_header.csv"
EMPTY = FIXTURES / "empty.csv"
LOADED_AT = datetime(2026, 1, 1, tzinfo=UTC)

CLEAN_ORDERS = (
    "order_id,user_id,eval_set,order_number,order_dow,order_hour_of_day,"
    "days_since_prior_order\n"
    "3001,21,prior,1,2,14,\n"
    "3002,21,prior,2,3,9,7\n"
)


def _write_clean(path: Path, content: str = CLEAN_ORDERS) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


async def _order_count(session: AsyncSession) -> int:
    return (await session.execute(select(func.count()).select_from(Order))).scalar_one()


async def _log_count(session: AsyncSession) -> int:
    return (await session.execute(select(func.count()).select_from(IngestLog))).scalar_one()


async def test_first_load_is_loaded(session: AsyncSession, tmp_path: Path) -> None:
    path = _write_clean(tmp_path / "orders.csv")

    result = await load_orders(session, path)

    assert result.status == "loaded"
    assert (result.rows_in, result.rows_loaded, result.rows_rejected) == (2, 2, 0)

    row = await session.get(IngestLog, result.message_id)
    assert row is not None
    assert row.status == "loaded"


async def test_second_load_is_skipped(session: AsyncSession, tmp_path: Path) -> None:
    path = _write_clean(tmp_path / "orders.csv")
    await load_orders(session, path)

    again = await load_orders(session, path)

    assert again.status == "skipped"
    assert await _order_count(session) == 2
    assert await _log_count(session) == 1


async def test_changed_file_loads_only_new_rows(session: AsyncSession, tmp_path: Path) -> None:
    path = _write_clean(tmp_path / "orders.csv")
    first = await load_orders(session, path)

    _write_clean(path, CLEAN_ORDERS + "3003,21,prior,3,4,10,5\n")
    changed = await load_orders(session, path)

    assert changed.message_id != first.message_id
    assert changed.rows_loaded == 1
    assert await _order_count(session) == 3
    assert await _log_count(session) == 2


async def test_partial_file_status(session: AsyncSession) -> None:
    result = await load_orders(session, ORDERS)

    assert result.status == "partial"
    assert result.rows_rejected == 3


async def test_bad_header_fails(session: AsyncSession) -> None:
    result = await load_orders(session, BAD_HEADER)

    assert result.status == "failed"
    assert result.error is not None
    assert await _order_count(session) == 0


async def test_empty_file_fails(session: AsyncSession) -> None:
    result = await load_orders(session, EMPTY)

    assert result.status == "failed"
    assert await _order_count(session) == 0


async def test_counts_reconcile(session: AsyncSession) -> None:
    result = await load_census(session, CENSUS, LOADED_AT)

    assert result.rows_in == result.rows_loaded + result.rows_rejected


async def test_message_id_is_stable(session: AsyncSession, tmp_path: Path) -> None:
    path = _write_clean(tmp_path / "orders.csv")

    first = await load_orders(session, path)
    second = await load_orders(session, path)

    assert first.message_id == second.message_id


async def test_message_id_differs_for_different_bytes(
    session: AsyncSession,
    tmp_path: Path,
) -> None:
    first = await load_orders(session, _write_clean(tmp_path / "a.csv"))
    second = await load_orders(
        session,
        _write_clean(tmp_path / "b.csv", CLEAN_ORDERS.replace("3001", "3901")),
    )

    assert first.message_id != second.message_id


async def test_bom_is_tolerated(session: AsyncSession, tmp_path: Path) -> None:
    path = tmp_path / "bom.csv"
    path.write_text(CLEAN_ORDERS, encoding="utf-8-sig")

    result = await load_orders(session, path)

    assert result.status == "loaded"
    assert result.rows_loaded == 2


async def test_failed_file_is_retried_in_place(session: AsyncSession) -> None:
    first = await load_orders(session, BAD_HEADER)
    second = await load_orders(session, BAD_HEADER)

    assert first.status == "failed"
    assert second.status == "failed"
    assert await _log_count(session) == 1


async def test_duplicate_rows_count_as_rejected(session: AsyncSession) -> None:
    result = await load_orders(session, ORDERS)

    assert result.rows_in == result.rows_loaded + result.rows_rejected
    assert result.rows_rejected >= 3
