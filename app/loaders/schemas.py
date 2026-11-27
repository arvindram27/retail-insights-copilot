"""Validated row models produced by the parsers."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, Field


class ProductRow(BaseModel):
    product_id: int
    name: str = Field(min_length=1)
    aisle: str | None = None
    department: str | None = None


class OrderRow(BaseModel):
    order_id: int
    user_id: int
    order_number: int
    dow: int | None = Field(default=None, ge=0, le=6)
    hour: int | None = Field(default=None, ge=0, le=23)
    days_since_prior: int | None = Field(default=None, ge=0)
    eval_set: str | None = None


class OrderItemRow(BaseModel):
    order_id: int
    product_id: int
    add_to_cart_order: int | None = None
    reordered: bool | None = None


class OffProductRow(BaseModel):
    barcode: str
    name: str | None = None
    brands: str | None = None
    categories: str | None = None
    nutriscore: str | None = None
    ingredients_text: str | None = None
    fetched_at: datetime


class CensusRow(BaseModel):
    series_code: str
    period: date
    seasonally_adj: bool
    category: str | None = None
    value_usd_millions: Decimal | None = None
    error_data: str | None = None
    loaded_at: datetime
