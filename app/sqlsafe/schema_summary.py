"""Static schema and policy for the read-only SQL guard.

Kept as a literal so it can be reviewed. A test asserts it matches
Base.metadata exactly, so the two cannot drift.
"""

from __future__ import annotations

READABLE_TABLES: dict[str, tuple[str, ...]] = {
    "products": ("product_id", "name", "aisle", "department"),
    "orders": (
        "order_id",
        "user_id",
        "order_number",
        "dow",
        "hour",
        "days_since_prior",
        "eval_set",
    ),
    "order_items": ("order_id", "product_id", "add_to_cart_order", "reordered"),
    "off_products": (
        "barcode",
        "name",
        "brands",
        "categories",
        "nutriscore",
        "ingredients_text",
        "fetched_at",
    ),
    "census_sales": (
        "series_code",
        "period",
        "seasonally_adj",
        "category",
        "value_usd_millions",
        "error_data",
        "loaded_at",
    ),
}

BLOCKED_TABLES: frozenset[str] = frozenset({"runs", "approvals", "ingest_log", "budget_ledger"})

ALLOWED_SCHEMAS: frozenset[str] = frozenset({"", "public"})

ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs",
        "avg",
        "btrim",
        "case",
        "cast",
        "ceil",
        "char_length",
        "coalesce",
        "concat",
        "count",
        "date_part",
        "date_trunc",
        "dense_rank",
        "extract",
        "floor",
        "greatest",
        "lag",
        "lead",
        "least",
        "length",
        "lower",
        "ltrim",
        "max",
        "min",
        "nullif",
        "rank",
        "replace",
        "round",
        "row_number",
        "rtrim",
        "substring",
        "sum",
        "timestamp_trunc",
        "to_char",
        "trim",
        "upper",
    }
)

DENIED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "current_setting",
        "dblink",
        "dblink_exec",
        "lo_create",
        "lo_export",
        "lo_import",
        "lo_unlink",
        "pg_cancel_backend",
        "pg_ls_dir",
        "pg_read_binary_file",
        "pg_read_file",
        "pg_reload_conf",
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_stat_file",
        "pg_terminate_backend",
        "query_to_xml",
        "set_config",
        "xpath",
    }
)
