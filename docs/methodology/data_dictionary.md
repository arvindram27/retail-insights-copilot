# Data dictionary

This page describes the eight tables in the project database. Every table is
created from the SQLAlchemy models, and P9 replaces creation with migrations.

## products

One row per catalogue product.

- `product_id`: integer primary key.
- `name`: product name, required.
- `aisle`: aisle name, not an id.
- `department`: department name, not an id.

## orders

One row per order.

- `order_id`: integer primary key.
- `user_id`: the customer who placed the order.
- `order_number`: the sequence number of this order for that customer.
- `dow`: day of week, 0 to 6.
- `hour`: hour of day, 0 to 23.
- `days_since_prior`: days since the customer's previous order; empty on a first order.
- `eval_set`: `prior` or `train`. Values are not verified against the real files (P10).

## order_items

One row per product in an order.

- `order_id` and `product_id`: a composite primary key.
- `add_to_cart_order`: position in the basket.
- `reordered`: whether the customer had bought this product before.

## off_products

One row per Open Food Facts product sample.

- `barcode`: text primary key, so leading zeros survive.
- `name`, `brands`, `categories`, `ingredients_text`: optional text.
- `nutriscore`: letter grade a to e, or empty.
- `fetched_at`: when the sample was fetched.

## census_sales

One row per series, month and seasonal adjustment.

- `series_code`, `period`, `seasonally_adj`: a composite primary key.
- `period`: a date set to the first day of the month.
- `category`: the reported category.
- `value_usd_millions`: the numeric value, or empty when suppressed.
- `error_data`: the raw flag from the source, for example a suppression marker.
- `loaded_at`: when the row was loaded.

## ingest_log

One row per loaded file, keyed by `message_id`.

- `source`: which loader wrote the row.
- `status`: `loaded`, `partial`, `skipped` or `failed`.
- `rows_in`, `rows_loaded`, `rows_rejected`: file counts that must reconcile.
- `error`: the reason a file failed.

## runs

One row per question asked through the API.

- `run_id`: text primary key, also the log and trace identifier.
- `question`: the question text. It is never written to logs.
- `path_taken`: `data`, `docs`, `trend` or `out_of_scope`.
- `sql_text`: the SQL shown to the user, when a data path ran.
- `sources`: a JSON list of `{kind, ref}` evidence items.
- `answer`: the answer text.
- `status`: `answered`, `refused`, `awaiting_approval` or `failed`.
- `tokens`, `cost_est`, `latency_ms`: usage and timing for the run.
- `created_at`: UTC creation time, set in code.

## approvals

One row per action that needs a human decision.

- `approval_id`: text primary key.
- `run_id`: the run that requested the action.
- `action`: what the run wanted to do.
- `payload`: a free-form JSON object.
- `status`: `pending`, `approved` or `rejected`.
- `decided_at`, `created_at`: decision and creation times.
