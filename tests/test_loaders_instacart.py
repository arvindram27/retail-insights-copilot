"""Instacart parser and loader tests. Fixtures are synthetic."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from app.db.models import OrderItem, Product
from app.loaders import instacart
from app.loaders.common import RejectedRow
from app.loaders.loader import load_order_items, load_orders, load_products
from app.loaders.schemas import OrderRow, ProductRow
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

FIXTURES = Path(__file__).parent / "fixtures" / "instacart"
PRODUCTS = FIXTURES / "products.csv"
AISLES = FIXTURES / "aisles.csv"
DEPARTMENTS = FIXTURES / "departments.csv"
ORDERS = FIXTURES / "orders.csv"
ORDER_ITEMS = FIXTURES / "order_products__prior.csv"


def _aisles() -> dict[int, str]:
    dims: dict[int, str] = {}
    for item in instacart.parse_aisles(AISLES):
        if not isinstance(item, RejectedRow):
            dims[item[0]] = item[1]
    return dims


def _departments() -> dict[int, str]:
    dims: dict[int, str] = {}
    for item in instacart.parse_departments(DEPARTMENTS):
        if not isinstance(item, RejectedRow):
            dims[item[0]] = item[1]
    return dims


def test_parse_products_rejects_bad_rows() -> None:
    items = list(instacart.parse_products(PRODUCTS, _aisles(), _departments()))
    rows = [item for item in items if isinstance(item, ProductRow)]
    rejects = [item for item in items if isinstance(item, RejectedRow)]

    assert len(rows) == 4
    assert len(rejects) == 2
    assert {reject.reason for reject in rejects} == {
        "product_name is empty",
        "unknown aisle_id 9",
    }


def test_parse_products_handles_a_quoted_comma() -> None:
    items = instacart.parse_products(PRODUCTS, _aisles(), _departments())
    rows = [item for item in items if isinstance(item, ProductRow)]

    bread = next(row for row in rows if row.product_id == 102)

    assert bread.name == "Sample Bread, Sliced"


async def test_load_products_counts(session: AsyncSession) -> None:
    result = await load_products(session, PRODUCTS, AISLES, DEPARTMENTS)

    assert result.rows_in == 6
    assert result.rows_loaded == 3
    assert result.rows_rejected == 3
    assert result.status == "partial"


async def test_load_products_stores_aisle_name(session: AsyncSession) -> None:
    await load_products(session, PRODUCTS, AISLES, DEPARTMENTS)

    product = await session.get(Product, 102)

    assert product is not None
    assert product.aisle == "bakery"
    assert product.department == "food"


def test_parse_orders_empty_days_since_prior_is_none() -> None:
    items = instacart.parse_orders(ORDERS)
    rows = [item for item in items if isinstance(item, OrderRow)]

    first = next(row for row in rows if row.order_id == 2001)

    assert first.days_since_prior is None


def test_parse_orders_rejects_bad_orders() -> None:
    items = instacart.parse_orders(ORDERS)
    rejects = [item for item in items if isinstance(item, RejectedRow)]

    reasons = {reject.reason for reject in rejects}

    assert reasons == {
        "eval_set not loaded: test",
        "order_dow out of range: 9",
        "order timing fields are not integers",
    }


async def test_load_orders_counts(session: AsyncSession) -> None:
    result = await load_orders(session, ORDERS)

    assert result.rows_in == 6
    assert result.rows_loaded == 3
    assert result.rows_rejected == 3


def test_parse_order_items_sets_boolean() -> None:
    rows = [
        item
        for item in instacart.parse_order_items(ORDER_ITEMS)
        if not isinstance(item, RejectedRow)
    ]

    assert rows[0].reordered is False
    assert rows[1].reordered is True


async def test_load_order_items_rejects_orphans(session: AsyncSession) -> None:
    await load_products(session, PRODUCTS, AISLES, DEPARTMENTS)
    await load_orders(session, ORDERS)

    result = await load_order_items(session, ORDER_ITEMS)

    assert result.rows_in == 5
    assert result.rows_loaded == 3
    assert result.rows_rejected == 2


async def test_parents_are_committed_before_children(session: AsyncSession) -> None:
    await load_products(session, PRODUCTS, AISLES, DEPARTMENTS)
    await load_orders(session, ORDERS)
    await load_order_items(session, ORDER_ITEMS)

    rows = (await session.execute(select(OrderItem))).scalars().all()

    assert len(rows) == 3


def test_parsers_stream() -> None:
    assert isinstance(instacart.parse_orders(ORDERS), Iterator)
