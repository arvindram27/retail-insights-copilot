"""Validator tests. Dialect-neutral SQL only."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.db.models import Base
from app.sqlsafe.schema_summary import BLOCKED_TABLES, READABLE_TABLES
from app.sqlsafe.validator import Refusal, ValidatedQuery, validate_sql
from eval.golden import load_golden

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = PROJECT_ROOT / "eval" / "golden.jsonl"

ACCEPTED = [
    "SELECT 1",
    "SELECT name FROM products",
    "SELECT name, aisle FROM products",
    "SELECT p.name FROM products AS p",
    "SELECT p.name, o.order_id FROM products AS p JOIN orders AS o ON o.order_id = 1",
    "SELECT count(*) FROM order_items",
    "SELECT category, sum(value_usd_millions) FROM census_sales GROUP BY category",
    "SELECT name FROM products WHERE name IN (SELECT name FROM off_products)",
    "WITH recent AS (SELECT order_id FROM orders) SELECT * FROM recent",
    "SELECT name FROM products UNION SELECT name FROM off_products",
    "sElEcT * fRoM products",
    "SELECT * FROM public.products",
    "SELECT * FROM products LIMIT 5",
    "SELECT 'a:b' AS v",
]

REFUSED = [
    ("", "R001"),
    ("   ", "R001"),
    ("SELECT 'unterminated", "R002"),
    ("SELECT 1; SELECT 2", "R003"),
    ("SELECT 1; DROP TABLE products", "R003"),
    ("INSERT INTO products (product_id) VALUES (1)", "R004"),
    ("UPDATE products SET name = 'x'", "R004"),
    ("DELETE FROM products", "R004"),
    ("CREATE TABLE t (id integer)", "R004"),
    ("DROP TABLE products", "R004"),
    ("GRANT SELECT ON products TO someone", "R004"),
    ("PRAGMA foreign_keys", "R004"),
    ("SET x = 1", "R004"),
    ("EXPLAIN SELECT 1", "R004"),
    ("COPY products FROM 'x'", "R004"),
    ("CALL my_proc()", "R004"),
    ("SELECT * INTO backup FROM products", "R005"),
    ("SELECT * FROM products FOR UPDATE", "R006"),
    ("WITH x AS (DELETE FROM products RETURNING product_id) SELECT * FROM x", "R007"),
    ("SELECT * FROM runs", "R008"),
    ("SELECT * FROM approvals", "R008"),
    ("SELECT * FROM ingest_log", "R008"),
    ("SELECT * FROM budget_ledger", "R008"),
    ("SELECT * FROM unknown_table", "R008"),
    ("SELECT * FROM pg_catalog.pg_class", "R008"),
    ("SELECT * FROM information_schema.tables", "R008"),
    ('SELECT * FROM "runs"', "R008"),
    ("SELECT * FROM produc\u200bts", "R008"),
    ("SELECT pg_sleep(1)", "R009"),
    ("SELECT set_config('a', 'b', false)", "R009"),
    ("SELECT frobnicate(1)", "R009"),
    ("SELECT nope FROM products", "R010"),
    ("SELECT products.nope FROM products", "R010"),
    ("SELECT * FROM products, orders", "R011"),
    ("SELECT * FROM products CROSS JOIN orders", "R011"),
    ("SELECT * FROM products LIMIT 0", "R012"),
    ("SELECT * FROM products LIMIT -5", "R012"),
    ("WITH RECURSIVE t AS (SELECT 1) SELECT * FROM t", "R014"),
]


@pytest.mark.parametrize("sql", ACCEPTED)
def test_accepted(sql: str) -> None:
    result = validate_sql(sql)

    assert isinstance(result, ValidatedQuery)
    assert "LIMIT" in result.sql.upper()


@pytest.mark.parametrize(("sql", "code"), REFUSED)
def test_refused(sql: str, code: str) -> None:
    result = validate_sql(sql)

    assert isinstance(result, Refusal)
    assert result.code == code
    assert result.reason


def test_missing_limit_is_injected() -> None:
    result = validate_sql("SELECT name FROM products")

    assert isinstance(result, ValidatedQuery)
    assert result.limit == 1000
    assert "LIMIT 1000" in result.sql


def test_high_limit_is_capped() -> None:
    result = validate_sql("SELECT name FROM products LIMIT 5000")

    assert isinstance(result, ValidatedQuery)
    assert result.limit == 1000


def test_low_limit_is_kept() -> None:
    result = validate_sql("SELECT name FROM products LIMIT 5")

    assert isinstance(result, ValidatedQuery)
    assert result.limit == 5


def test_emitted_sql_revalidates() -> None:
    result = validate_sql("SELECT name FROM products")

    assert isinstance(result, ValidatedQuery)

    again = validate_sql(result.sql)

    assert isinstance(again, ValidatedQuery)
    assert again.sql == result.sql


def test_alias_columns_are_resolved() -> None:
    result = validate_sql("SELECT p.name FROM products AS p")

    assert isinstance(result, ValidatedQuery)


def test_refusal_is_json_serialisable() -> None:
    refusal = validate_sql("DROP TABLE products")

    assert isinstance(refusal, Refusal)
    assert "R004" in refusal.model_dump_json()


def test_schema_summary_matches_models() -> None:
    tables = Base.metadata.tables

    assert set(READABLE_TABLES) | set(BLOCKED_TABLES) == set(tables)

    for name, columns in READABLE_TABLES.items():
        assert set(columns) == set(tables[name].columns.keys())


def test_blocked_tables_are_exactly_the_private_ones() -> None:
    assert BLOCKED_TABLES == frozenset({"runs", "approvals", "ingest_log", "budget_ledger"})


def test_and_is_accepted() -> None:
    result = validate_sql("SELECT count(*) FROM orders WHERE user_id = 11 AND order_number = 1")

    assert isinstance(result, ValidatedQuery)


def test_or_is_accepted() -> None:
    result = validate_sql("SELECT count(*) FROM orders WHERE user_id = 11 OR user_id = 12")

    assert isinstance(result, ValidatedQuery)


def test_nested_and_or_is_accepted() -> None:
    sql = "SELECT count(*) FROM orders WHERE (user_id = 11 OR user_id = 12) AND order_number = 1"

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_disallowed_function_inside_and_is_refused() -> None:
    result = validate_sql("SELECT count(*) FROM orders WHERE user_id = 11 AND load_extension('x')")

    assert isinstance(result, Refusal)
    assert result.code == "R009"
    assert "load_extension" in result.reason


def test_case_is_accepted() -> None:
    sql = "SELECT CASE WHEN aisle = 'dairy' THEN name ELSE 'other' END AS label FROM products"

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_denied_function_inside_case_is_refused() -> None:
    result = validate_sql("SELECT CASE WHEN 1 = 1 THEN pg_sleep(1) ELSE 0 END")

    assert isinstance(result, Refusal)
    assert result.code == "R009"
    assert "pg_sleep" in result.reason


def test_date_and_time_functions_are_accepted() -> None:
    sql = "SELECT date_trunc('month', period), to_char(period, 'YYYY-MM') FROM census_sales"

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_window_functions_are_accepted() -> None:
    sql = (
        "SELECT rank() OVER (ORDER BY value_usd_millions), "
        "dense_rank() OVER (ORDER BY value_usd_millions), "
        "row_number() OVER (ORDER BY period), "
        "lag(value_usd_millions) OVER (ORDER BY period), "
        "lead(value_usd_millions) OVER (ORDER BY period) "
        "FROM census_sales"
    )

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_derived_table_in_from_is_accepted() -> None:
    sql = (
        "SELECT category, total FROM ("
        "SELECT category, sum(value_usd_millions) AS total "
        "FROM census_sales GROUP BY category) AS totals"
    )

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_cte_is_accepted() -> None:
    sql = (
        "WITH totals AS ("
        "SELECT category, sum(value_usd_millions) AS total "
        "FROM census_sales GROUP BY category) "
        "SELECT totals.category FROM totals"
    )

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_derived_alias_with_unknown_column_is_refused() -> None:
    result = validate_sql("SELECT totals.nope FROM (SELECT category FROM census_sales) AS totals")

    assert isinstance(result, Refusal)
    assert result.code == "R010"
    assert "nope" in result.reason


def test_cte_named_like_blocked_table_does_not_open_it() -> None:
    result = validate_sql("WITH runs AS (SELECT * FROM runs) SELECT * FROM runs")

    assert isinstance(result, Refusal)
    assert result.code == "R008"


def test_recursive_cte_in_derived_table_is_refused() -> None:
    sql = "WITH RECURSIVE t AS (SELECT 1 UNION ALL SELECT 1) SELECT * FROM t"

    result = validate_sql(sql)

    assert isinstance(result, Refusal)
    assert result.code == "R014"


def test_write_inside_cte_is_refused() -> None:
    sql = (
        "WITH x AS (INSERT INTO products (product_id) VALUES (1) RETURNING product_id) "
        "SELECT * FROM x"
    )

    result = validate_sql(sql)

    assert isinstance(result, Refusal)
    assert result.code == "R007"


def test_strftime_is_still_refused() -> None:
    result = validate_sql("SELECT strftime('%Y', period) FROM census_sales")

    assert isinstance(result, Refusal)
    assert result.code == "R009"


def test_golden_reference_sql_still_validates() -> None:
    records = [record for record in load_golden(GOLDEN) if record.reference_sql]

    assert records
    for record in records:
        assert isinstance(validate_sql(record.reference_sql or ""), ValidatedQuery), record.id


def test_select_alias_in_top_level_order_by_is_accepted() -> None:
    sql = (
        "SELECT aisle, count(*) AS product_count FROM products "
        "GROUP BY aisle ORDER BY product_count DESC"
    )

    assert isinstance(validate_sql(sql), ValidatedQuery)


def test_select_alias_outside_top_level_order_by_is_refused() -> None:
    queries = [
        (
            "SELECT aisle, count(*) AS product_count FROM products "
            "WHERE product_count > 1 GROUP BY aisle"
        ),
        (
            "SELECT aisle, count(*) AS product_count FROM products "
            "GROUP BY aisle HAVING product_count > 1"
        ),
        (
            "SELECT aisle, count(*) AS product_count, "
            "row_number() OVER (ORDER BY product_count) FROM products GROUP BY aisle"
        ),
    ]
    for sql in queries:
        result = validate_sql(sql)
        assert isinstance(result, Refusal)
        assert result.code == "R010"


def test_unknown_order_by_name_is_refused() -> None:
    result = validate_sql("SELECT aisle FROM products ORDER BY unknown_column")

    assert isinstance(result, Refusal)
    assert result.code == "R010"
