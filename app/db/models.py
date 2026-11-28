"""SQLAlchemy models for the nine tables in PRD section 7.

Dialect-neutral types only (Integer, Text, Boolean, JSON, Numeric, Date,
DateTime) so the same models run on the SQLite harness (P1-P8) and on Postgres
(P9). SQLite-only behaviour is recorded in docs/sqlite-assumptions.md and is
re-tested at P9.

This module makes no model, network or database call at import time.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """UTC timestamp supplied by code, never by a database default."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for every table."""


class Product(Base):
    __tablename__ = "products"

    product_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # Names, not ids (confirmed P1 design answer 4).
    aisle: Mapped[str | None] = mapped_column(Text)
    department: Mapped[str | None] = mapped_column(Text)


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    order_number: Mapped[int] = mapped_column(Integer, nullable=False)
    dow: Mapped[int | None] = mapped_column(Integer)
    hour: Mapped[int | None] = mapped_column(Integer)
    days_since_prior: Mapped[int | None] = mapped_column(Integer)
    # VERIFY AT P10 (register SA-019): Instacart eval_set holds "prior" or "train".
    eval_set: Mapped[str | None] = mapped_column(Text)


class OrderItem(Base):
    __tablename__ = "order_items"

    # Composite primary key (confirmed P1 design answer 2).
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.order_id"), primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.product_id"),
        primary_key=True,
    )
    add_to_cart_order: Mapped[int | None] = mapped_column(Integer)
    reordered: Mapped[bool | None] = mapped_column(Boolean)


class OffProduct(Base):
    __tablename__ = "off_products"

    # Text, never Integer: barcodes carry leading zeros.
    barcode: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str | None] = mapped_column(Text)
    brands: Mapped[str | None] = mapped_column(Text)
    categories: Mapped[str | None] = mapped_column(Text)
    # Letter grade a-e (confirmed P1 design answer 9), nullable.
    nutriscore: Mapped[str | None] = mapped_column(Text)
    ingredients_text: Mapped[str | None] = mapped_column(Text)
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime)


class CensusSale(Base):
    __tablename__ = "census_sales"

    # Unique on (series_code, period, seasonally_adj), implemented as the
    # composite primary key: SQLAlchemy needs a primary key and no surrogate
    # column is specified.
    series_code: Mapped[str] = mapped_column(Text, primary_key=True)
    period: Mapped[date] = mapped_column(Date, primary_key=True)
    seasonally_adj: Mapped[bool] = mapped_column(Boolean, primary_key=True)
    category: Mapped[str | None] = mapped_column(Text)
    value_usd_millions: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    # Kept per Project Document D13; absent from PRD section 7 (difference D-1).
    error_data: Mapped[str | None] = mapped_column(Text)
    loaded_at: Mapped[datetime | None] = mapped_column(DateTime)


class IngestLog(Base):
    __tablename__ = "ingest_log"

    # "message_id (unique)" is the primary key; idempotency is by message id.
    message_id: Mapped[str] = mapped_column(Text, primary_key=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    rows_in: Mapped[int | None] = mapped_column(Integer)
    rows_loaded: Mapped[int | None] = mapped_column(Integer)
    rows_rejected: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text)


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint(
            "path_taken IN ('data', 'docs', 'trend', 'out_of_scope')",
            name="ck_runs_path_taken",
        ),
        CheckConstraint(
            "status IN ('answered', 'refused', 'awaiting_approval', 'failed')",
            name="ck_runs_status",
        ),
    )

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    path_taken: Mapped[str | None] = mapped_column(Text)
    sql_text: Mapped[str | None] = mapped_column(Text)
    # JSON list of {"kind", "ref"} objects; shape checked in code at P3/P4.
    sources: Mapped[list[dict[str, str]] | None] = mapped_column(JSON)
    answer: Mapped[str | None] = mapped_column(Text)
    # "failed" is an addition to the PRD set (register SA-020).
    status: Mapped[str | None] = mapped_column(Text)
    tokens: Mapped[int | None] = mapped_column(Integer)
    # USD with 6 decimals (confirmed P1 design answer 10).
    cost_est: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)


class BudgetLedger(Base):
    __tablename__ = "budget_ledger"

    # UTC day key, matching runs.created_at; one row per day.
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False, default=Decimal("0"))


class Approval(Base):
    __tablename__ = "approvals"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'approved', 'rejected')",
            name="ck_approvals_status",
        ),
    )

    approval_id: Mapped[str] = mapped_column(Text, primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), nullable=False)
    action: Mapped[str | None] = mapped_column(Text)
    # Free-form JSON object; shape checked in code at P3/P4.
    payload: Mapped[dict | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    decided_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
