# Load rules

These are the rules the loaders follow when a file enters the database.

## One file, one message

Every load is identified by a `message_id`: the SHA-256 of the source name plus
the SHA-256 of the file bytes, hashed in 1 MB chunks so a large file is never
read whole into memory.

## Rows in, rows out

The counts must always reconcile:

```
rows_in = rows_loaded + rows_rejected
```

`rows_in` counts data rows, not the header. `rows_rejected` includes rows that
failed parsing and rows that were ignored because their key already existed.

## Duplicates

Inserts use insert-or-ignore, so a duplicate primary key is skipped by the
database rather than raised as an error. A skipped duplicate counts as
rejected, with the aggregated reason "duplicate key". No in-memory set of seen
keys is kept, because a real order file can hold tens of millions of rows.

## Order of writes

Parents are written before children. Products and orders are committed before
order items. A child whose parent is missing is rejected before insert, with a
reason, instead of relying on a database foreign-key error.

## Transactions

Each file is one transaction: every batch and its `ingest_log` row commit
together. A malformed header or an unreadable file writes nothing; the failure
is recorded as its own `ingest_log` row with status `failed`.

A valid file with some bad rows is a partial load: good rows are written and the
bad ones are counted.

## Reloads

A second load of the same bytes is skipped when the existing row is `loaded` or
`partial`. A file with status `failed` is retried, and its `ingest_log` row is
updated in place rather than duplicated.

A changed file has a new `message_id`, so it is loaded again; existing keys are
ignored and new rows are added.

## Batching

Rows are inserted in batches of 500. The batch size is a constant, not a
setting, so the count behaviour stays predictable.
