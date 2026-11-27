"""Parsers for the synthetic Instacart fixtures.

The real file layout is VERIFY AT P10 (Project Document M2). Every value in
these fixtures is synthetic and never copied from the dataset.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from app.loaders.common import RejectedRow, iter_csv, optional_int
from app.loaders.schemas import OrderItemRow, OrderRow, ProductRow

AISLE_HEADER = ("aisle_id", "aisle")
DEPARTMENT_HEADER = ("department_id", "department")
PRODUCT_HEADER = ("product_id", "product_name", "aisle_id", "department_id")
ORDER_HEADER = (
    "order_id",
    "user_id",
    "eval_set",
    "order_number",
    "order_dow",
    "order_hour_of_day",
    "days_since_prior_order",
)
ORDER_ITEM_HEADER = ("order_id", "product_id", "add_to_cart_order", "reordered")

LOADED_EVAL_SETS = ("prior", "train")


def parse_aisles(path: Path) -> Iterator[tuple[int, str] | RejectedRow]:
    for number, row in iter_csv(path, AISLE_HEADER):
        try:
            yield int(row["aisle_id"]), row["aisle"].strip()
        except (TypeError, ValueError):
            yield RejectedRow(row_number=number, reason="aisle_id is not an integer")


def parse_departments(path: Path) -> Iterator[tuple[int, str] | RejectedRow]:
    for number, row in iter_csv(path, DEPARTMENT_HEADER):
        try:
            yield int(row["department_id"]), row["department"].strip()
        except (TypeError, ValueError):
            yield RejectedRow(row_number=number, reason="department_id is not an integer")


def parse_products(
    path: Path,
    aisles: dict[int, str],
    departments: dict[int, str],
) -> Iterator[ProductRow | RejectedRow]:
    for number, row in iter_csv(path, PRODUCT_HEADER):
        try:
            product_id = int(row["product_id"])
            aisle_id = optional_int(row["aisle_id"], field="aisle_id")
            department_id = optional_int(row["department_id"], field="department_id")
        except (TypeError, ValueError):
            yield RejectedRow(row_number=number, reason="product id fields are not integers")
            continue
        name = row["product_name"].strip()
        if not name:
            yield RejectedRow(row_number=number, reason="product_name is empty")
            continue
        if aisle_id is None or aisle_id not in aisles:
            yield RejectedRow(row_number=number, reason=f"unknown aisle_id {row['aisle_id']}")
            continue
        if department_id is None or department_id not in departments:
            yield RejectedRow(
                row_number=number,
                reason=f"unknown department_id {row['department_id']}",
            )
            continue
        yield ProductRow(
            product_id=product_id,
            name=name,
            aisle=aisles[aisle_id],
            department=departments[department_id],
        )


def parse_orders(path: Path) -> Iterator[OrderRow | RejectedRow]:
    for number, row in iter_csv(path, ORDER_HEADER):
        try:
            order_id = int(row["order_id"])
            user_id = int(row["user_id"])
            order_number = int(row["order_number"])
        except (TypeError, ValueError):
            yield RejectedRow(row_number=number, reason="order id fields are not integers")
            continue
        eval_set = row["eval_set"].strip()
        if eval_set not in LOADED_EVAL_SETS:
            # VERIFY AT P10: the real file also has "test" rows; the user decides then.
            yield RejectedRow(row_number=number, reason=f"eval_set not loaded: {eval_set}")
            continue
        try:
            dow = optional_int(row["order_dow"], field="order_dow")
            hour = optional_int(row["order_hour_of_day"], field="order_hour_of_day")
            days = optional_int(row["days_since_prior_order"], field="days_since_prior_order")
        except (TypeError, ValueError):
            yield RejectedRow(row_number=number, reason="order timing fields are not integers")
            continue
        if dow is not None and not 0 <= dow <= 6:
            yield RejectedRow(row_number=number, reason=f"order_dow out of range: {dow}")
            continue
        if hour is not None and not 0 <= hour <= 23:
            yield RejectedRow(row_number=number, reason=f"order_hour_of_day out of range: {hour}")
            continue
        yield OrderRow(
            order_id=order_id,
            user_id=user_id,
            order_number=order_number,
            dow=dow,
            hour=hour,
            days_since_prior=days,
            eval_set=eval_set,
        )


def parse_order_items(path: Path) -> Iterator[OrderItemRow | RejectedRow]:
    for number, row in iter_csv(path, ORDER_ITEM_HEADER):
        try:
            order_id = int(row["order_id"])
            product_id = int(row["product_id"])
            add_to_cart = optional_int(row["add_to_cart_order"], field="add_to_cart_order")
        except (TypeError, ValueError):
            yield RejectedRow(row_number=number, reason="order item fields are not integers")
            continue
        raw_reordered = row["reordered"].strip()
        if raw_reordered not in ("0", "1"):
            yield RejectedRow(
                row_number=number,
                reason=f"reordered is not 0 or 1: {raw_reordered}",
            )
            continue
        yield OrderItemRow(
            order_id=order_id,
            product_id=product_id,
            add_to_cart_order=add_to_cart,
            reordered=raw_reordered == "1",
        )
