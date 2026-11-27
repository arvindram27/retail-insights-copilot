"""Load parsed rows into the database with idempotent ingest_log records.

Insert-or-ignore uses SQLite's ON CONFLICT DO NOTHING. Postgres has the same
semantics but a different import, so only SQLite is supported until P9 adds the
Postgres branch (register SA-021).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import CensusSale, IngestLog, OffProduct, Order, OrderItem, Product
from app.loaders import census, instacart, openfoodfacts
from app.loaders.common import LoaderError, RejectedRow, file_sha256, message_id
from app.loaders.schemas import CensusRow, OffProductRow, OrderItemRow, OrderRow, ProductRow

BATCH_SIZE = 500
LoadStatus = Literal["loaded", "partial", "skipped", "failed"]
SKIP_STATUSES = ("loaded", "partial")


class LoadResult(BaseModel):
    message_id: str
    status: LoadStatus
    rows_in: int
    rows_loaded: int
    rows_rejected: int
    error: str | None = None


def _product_values(row: ProductRow) -> dict[str, Any]:
    return {
        "product_id": row.product_id,
        "name": row.name,
        "aisle": row.aisle,
        "department": row.department,
    }


def _order_values(row: OrderRow) -> dict[str, Any]:
    return {
        "order_id": row.order_id,
        "user_id": row.user_id,
        "order_number": row.order_number,
        "dow": row.dow,
        "hour": row.hour,
        "days_since_prior": row.days_since_prior,
        "eval_set": row.eval_set,
    }


def _order_item_values(row: OrderItemRow) -> dict[str, Any]:
    return {
        "order_id": row.order_id,
        "product_id": row.product_id,
        "add_to_cart_order": row.add_to_cart_order,
        "reordered": row.reordered,
    }


def _off_values(row: OffProductRow) -> dict[str, Any]:
    return {
        "barcode": row.barcode,
        "name": row.name,
        "brands": row.brands,
        "categories": row.categories,
        "nutriscore": row.nutriscore,
        "ingredients_text": row.ingredients_text,
        "fetched_at": row.fetched_at,
    }


def _census_values(row: CensusRow) -> dict[str, Any]:
    return {
        "series_code": row.series_code,
        "period": row.period,
        "seasonally_adj": row.seasonally_adj,
        "category": row.category,
        "value_usd_millions": row.value_usd_millions,
        "error_data": row.error_data,
        "loaded_at": row.loaded_at,
    }


async def _insert_batch(
    session: AsyncSession,
    model: type[Any],
    rows: list[dict[str, Any]],
) -> int:
    dialect = session.get_bind().dialect.name
    if dialect != "sqlite":
        raise LoaderError(f"insert-or-ignore is not implemented for {dialect} (SA-021)")
    statement = sqlite_insert(model).values(rows).on_conflict_do_nothing()
    result = await session.execute(statement)
    return max(int(result.rowcount or 0), 0)


async def _drop_orphans(
    session: AsyncSession,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    order_ids = {row["order_id"] for row in rows}
    product_ids = {row["product_id"] for row in rows}
    orders = set(
        (
            await session.execute(select(Order.order_id).where(Order.order_id.in_(order_ids)))
        ).scalars()
    )
    products = set(
        (
            await session.execute(
                select(Product.product_id).where(Product.product_id.in_(product_ids))
            )
        ).scalars()
    )
    kept = [row for row in rows if row["order_id"] in orders and row["product_id"] in products]
    return kept, len(rows) - len(kept)


async def _consume(
    session: AsyncSession,
    parsed: Iterable[Any],
    model: type[Any],
    to_values: Callable[[Any], dict[str, Any]],
    *,
    drop_orphans: bool = False,
) -> tuple[int, int, int]:
    rows_in = 0
    loaded = 0
    rejected = 0
    batch: list[dict[str, Any]] = []

    async def flush() -> None:
        nonlocal loaded, rejected, batch
        if not batch:
            return
        payload = batch
        batch = []
        if drop_orphans:
            payload, dropped = await _drop_orphans(session, payload)
            rejected += dropped
        if not payload:
            return
        inserted = await _insert_batch(session, model, payload)
        loaded += inserted
        rejected += len(payload) - inserted

    for item in parsed:
        rows_in += 1
        if isinstance(item, RejectedRow):
            rejected += 1
            continue
        batch.append(to_values(item))
        if len(batch) >= BATCH_SIZE:
            await flush()
    await flush()
    return rows_in, loaded, rejected


async def _record_failure(
    session: AsyncSession,
    mid: str,
    source: str,
    reason: str,
) -> None:
    await session.rollback()
    row = await session.get(IngestLog, mid)
    if row is None:
        session.add(
            IngestLog(
                message_id=mid,
                source=source,
                status="failed",
                rows_in=0,
                rows_loaded=0,
                rows_rejected=0,
                error=reason,
            )
        )
    else:
        row.status = "failed"
        row.rows_in = 0
        row.rows_loaded = 0
        row.rows_rejected = 0
        row.error = reason
    await session.commit()


async def _record_success(
    session: AsyncSession,
    mid: str,
    source: str,
    rows_in: int,
    loaded: int,
    rejected: int,
) -> LoadStatus:
    status: LoadStatus = "partial" if rejected else "loaded"
    row = await session.get(IngestLog, mid)
    if row is None:
        session.add(
            IngestLog(
                message_id=mid,
                source=source,
                status=status,
                rows_in=rows_in,
                rows_loaded=loaded,
                rows_rejected=rejected,
                error=None,
            )
        )
    else:
        row.status = status
        row.rows_in = rows_in
        row.rows_loaded = loaded
        row.rows_rejected = rejected
        row.error = None
    await session.commit()
    return status


async def _run(
    session: AsyncSession,
    *,
    source: str,
    mid: str,
    build: Callable[[], Iterable[Any]],
    model: type[Any],
    to_values: Callable[[Any], dict[str, Any]],
    drop_orphans: bool = False,
) -> LoadResult:
    existing = await session.get(IngestLog, mid)
    if existing is not None and existing.status in SKIP_STATUSES:
        return LoadResult(
            message_id=mid,
            status="skipped",
            rows_in=existing.rows_in or 0,
            rows_loaded=0,
            rows_rejected=0,
        )
    try:
        rows_in, loaded, rejected = await _consume(
            session,
            build(),
            model,
            to_values,
            drop_orphans=drop_orphans,
        )
    except LoaderError as error:
        await _record_failure(session, mid, source, str(error))
        return LoadResult(
            message_id=mid,
            status="failed",
            rows_in=0,
            rows_loaded=0,
            rows_rejected=0,
            error=str(error),
        )
    except Exception:
        await session.rollback()
        raise
    status = await _record_success(session, mid, source, rows_in, loaded, rejected)
    return LoadResult(
        message_id=mid,
        status=status,
        rows_in=rows_in,
        rows_loaded=loaded,
        rows_rejected=rejected,
    )


def _dims(parsed: Iterable[tuple[int, str] | RejectedRow], label: str) -> dict[int, str]:
    dims: dict[int, str] = {}
    for item in parsed:
        if isinstance(item, RejectedRow):
            raise LoaderError(f"{label} row {item.row_number}: {item.reason}")
        key, value = item
        dims[key] = value
    return dims


async def load_products(
    session: AsyncSession,
    products_path: Path,
    aisles_path: Path,
    departments_path: Path,
) -> LoadResult:
    mid = message_id(
        "instacart.products",
        file_sha256(aisles_path),
        file_sha256(departments_path),
        file_sha256(products_path),
    )

    def build() -> Iterable[Any]:
        aisles = _dims(instacart.parse_aisles(aisles_path), "aisle")
        departments = _dims(instacart.parse_departments(departments_path), "department")
        return instacart.parse_products(products_path, aisles, departments)

    return await _run(
        session,
        source="instacart.products",
        mid=mid,
        build=build,
        model=Product,
        to_values=_product_values,
    )


async def load_orders(session: AsyncSession, orders_path: Path) -> LoadResult:
    mid = message_id("instacart.orders", file_sha256(orders_path))
    return await _run(
        session,
        source="instacart.orders",
        mid=mid,
        build=lambda: instacart.parse_orders(orders_path),
        model=Order,
        to_values=_order_values,
    )


async def load_order_items(session: AsyncSession, order_items_path: Path) -> LoadResult:
    mid = message_id("instacart.order_items", file_sha256(order_items_path))
    return await _run(
        session,
        source="instacart.order_items",
        mid=mid,
        build=lambda: instacart.parse_order_items(order_items_path),
        model=OrderItem,
        to_values=_order_item_values,
        drop_orphans=True,
    )


async def load_off_products(
    session: AsyncSession,
    path: Path,
    fetched_at: datetime,
) -> LoadResult:
    mid = message_id("openfoodfacts.products", file_sha256(path))
    return await _run(
        session,
        source="openfoodfacts.products",
        mid=mid,
        build=lambda: openfoodfacts.parse_off_products(path, fetched_at),
        model=OffProduct,
        to_values=_off_values,
    )


async def load_census(
    session: AsyncSession,
    path: Path,
    loaded_at: datetime,
) -> LoadResult:
    mid = message_id("census.mrts", file_sha256(path))
    return await _run(
        session,
        source="census.mrts",
        mid=mid,
        build=lambda: census.parse_census(path, loaded_at),
        model=CensusSale,
        to_values=_census_values,
    )
