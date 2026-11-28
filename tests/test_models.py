"""Schema tests: creation, dropping, round-trips and constraints."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest
from app.db.models import (
    Approval,
    Base,
    CensusSale,
    IngestLog,
    OffProduct,
    Order,
    OrderItem,
    Product,
    Run,
)
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

EXPECTED_TABLES = {
    "products",
    "orders",
    "order_items",
    "off_products",
    "census_sales",
    "ingest_log",
    "runs",
    "approvals",
    "budget_ledger",
}


async def _tables(engine: AsyncEngine) -> set[str]:
    async with engine.connect() as conn:
        return set(await conn.run_sync(lambda c: inspect(c).get_table_names()))


async def _commit(session: AsyncSession, *rows: Any) -> None:
    session.add_all(rows)
    await session.commit()


def test_metadata_has_nine_tables() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


async def test_create_all_creates_nine(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    assert await _tables(engine) == EXPECTED_TABLES


async def test_drop_all_removes_nine(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(Base.metadata.drop_all)
    assert await _tables(engine) == set()


async def test_foreign_keys_pragma_is_on(session: AsyncSession) -> None:
    result = await session.execute(text("PRAGMA foreign_keys"))
    assert result.scalar_one() == 1


async def test_roundtrip_products(session: AsyncSession) -> None:
    await _commit(session, Product(product_id=1, name="Milk", aisle="dairy", department="food"))
    row = (await session.execute(select(Product))).scalar_one()
    assert (row.product_id, row.name, row.aisle, row.department) == (1, "Milk", "dairy", "food")


async def test_roundtrip_orders(session: AsyncSession) -> None:
    await _commit(
        session,
        Order(
            order_id=1,
            user_id=10,
            order_number=3,
            dow=2,
            hour=14,
            days_since_prior=7,
            eval_set="prior",
        ),
    )
    row = (await session.execute(select(Order))).scalar_one()
    assert (row.order_id, row.user_id, row.order_number, row.eval_set) == (1, 10, 3, "prior")


async def test_roundtrip_order_items(session: AsyncSession) -> None:
    await _commit(
        session,
        Product(product_id=1, name="Milk"),
        Order(order_id=1, user_id=10, order_number=1),
    )
    await _commit(
        session,
        OrderItem(order_id=1, product_id=1, add_to_cart_order=2, reordered=False),
    )
    row = (await session.execute(select(OrderItem))).scalar_one()
    assert (row.order_id, row.product_id, row.add_to_cart_order, row.reordered) == (1, 1, 2, False)


async def test_roundtrip_off_products(session: AsyncSession) -> None:
    await _commit(
        session,
        OffProduct(
            barcode="0001234567890",
            name="Milk",
            brands="Acme",
            categories="dairy",
            nutriscore="b",
            ingredients_text="milk",
            fetched_at=datetime.now(UTC),
        ),
    )
    row = (await session.execute(select(OffProduct))).scalar_one()
    assert row.barcode == "0001234567890"
    assert row.nutriscore == "b"


async def test_roundtrip_census_sales(session: AsyncSession) -> None:
    await _commit(
        session,
        CensusSale(
            series_code="MRTS",
            period=date(2024, 1, 1),
            seasonally_adj=False,
            category="food",
            value_usd_millions=Decimal("1234.500000"),
            error_data="",
            loaded_at=datetime.now(UTC),
        ),
    )
    row = (await session.execute(select(CensusSale))).scalar_one()
    assert (row.series_code, row.period, row.seasonally_adj) == ("MRTS", date(2024, 1, 1), False)


async def test_roundtrip_ingest_log(session: AsyncSession) -> None:
    await _commit(
        session,
        IngestLog(
            message_id="m-1",
            source="census",
            status="loaded",
            rows_in=5,
            rows_loaded=5,
            rows_rejected=0,
        ),
    )
    row = (await session.execute(select(IngestLog))).scalar_one()
    assert (row.message_id, row.rows_loaded) == ("m-1", 5)


async def test_roundtrip_runs(session: AsyncSession) -> None:
    await _commit(
        session,
        Run(
            run_id="run-1",
            question="How many orders?",
            path_taken="data",
            sql_text="SELECT 1",
            answer="1",
            status="answered",
            tokens=12,
            cost_est=Decimal("0.000123"),
            latency_ms=8,
        ),
    )
    row = (await session.execute(select(Run))).scalar_one()
    assert (row.run_id, row.path_taken, row.status, row.tokens) == ("run-1", "data", "answered", 12)
    assert row.created_at is not None


async def test_roundtrip_approvals(session: AsyncSession) -> None:
    await _commit(session, Run(run_id="run-1", question="q"))
    await _commit(
        session,
        Approval(approval_id="ap-1", run_id="run-1", action="save", payload={"k": "v"}),
    )
    row = (await session.execute(select(Approval))).scalar_one()
    assert (row.approval_id, row.status, row.payload) == ("ap-1", "pending", {"k": "v"})


async def test_not_null_rejected(session: AsyncSession) -> None:
    with pytest.raises(IntegrityError):
        await _commit(session, Product(product_id=1, name=None))


async def test_primary_key_duplicate_rejected(session: AsyncSession) -> None:
    await _commit(session, Product(product_id=1, name="A"))
    with pytest.raises(IntegrityError):
        await _commit(session, Product(product_id=1, name="B"))


async def test_unique_message_id(session: AsyncSession) -> None:
    await _commit(session, IngestLog(message_id="m1", source="census", status="loaded"))
    with pytest.raises(IntegrityError):
        await _commit(session, IngestLog(message_id="m1", source="census", status="loaded"))


async def test_foreign_key_enforced(session: AsyncSession) -> None:
    with pytest.raises(IntegrityError):
        await _commit(
            session,
            OrderItem(order_id=999, product_id=999, add_to_cart_order=1, reordered=False),
        )


async def test_check_approvals_status(session: AsyncSession) -> None:
    await _commit(session, Run(run_id="r1", question="q"))
    with pytest.raises(IntegrityError):
        await _commit(session, Approval(approval_id="a1", run_id="r1", status="maybe"))


async def test_check_runs_path_taken(session: AsyncSession) -> None:
    with pytest.raises(IntegrityError):
        await _commit(session, Run(run_id="r1", question="q", path_taken="bogus"))


async def test_check_runs_status(session: AsyncSession) -> None:
    with pytest.raises(IntegrityError):
        await _commit(session, Run(run_id="r1", question="q", status="bogus"))


async def test_census_unique_key(session: AsyncSession) -> None:
    key = {"series_code": "MRTS", "period": date(2024, 1, 1), "seasonally_adj": False}
    await _commit(session, CensusSale(**key))
    with pytest.raises(IntegrityError):
        await _commit(session, CensusSale(**key))


async def test_json_roundtrip(session: AsyncSession) -> None:
    sources = [{"kind": "sql", "ref": "SELECT 1"}]
    await _commit(session, Run(run_id="r1", question="q", sources=sources))
    row = (await session.execute(select(Run))).scalar_one()
    assert row.sources == sources


async def test_error_data_roundtrip(session: AsyncSession) -> None:
    await _commit(
        session,
        CensusSale(
            series_code="MRTS",
            period=date(2024, 2, 1),
            seasonally_adj=True,
            error_data="flag",
        ),
    )
    row = (await session.execute(select(CensusSale))).scalar_one()
    assert row.error_data == "flag"
