# SQLite assumptions register

This page is an engineering note, not a user guide. The project uses a small SQLite database now so the tests and the demo can run on any laptop without a server.
Postgres is planned for the production-style setup.
The table below lists the few places where SQLite behaves differently, so each one can be tested on Postgres later.

Purpose: record every assumption that holds only because P1-P8 run on temporary
SQLite databases. Each entry is re-tested on Postgres at P9.

Rules:
- Created at P0. Curated by **P1** from P1 onward.
- Any gate from P1 to P8 that relies on SQLite-only behaviour must add a row in
  the same change that introduces it. A change without a row is rejected.
- P2 tests stay on dialect-neutral SQL: single SELECT only, no PRAGMA, no
  `strftime`, no SQLite-only functions, no dependence on type affinity.
- At P9 every `OPEN` row is re-tested on Postgres and set to `VERIFIED` or
  `FAILED`. Any `FAILED` row blocks P9 done.

Status values: `OPEN` (not yet tested on Postgres), `VERIFIED`, `FAILED`.

P1 note: SA-001 to SA-007 and SA-013 were introduced by the P1 schema. Their
status stays `OPEN` until P9 re-tests them on Postgres.

P2 note: SA-008, SA-009 and SA-014 are exercised at P2 at validator level only
(the guard is proven, the database role and statement timeout are not). Their
status stays `OPEN` until P9.

P5 note: SA-002 to SA-005 are exercised at P5 (dates, numeric and booleans in
loader rows). Their status stays `OPEN` until P9. SA-021 is added by P5.

P6 note: SA-022 is added by P6. The documents path stores its vectors outside
the database, so roles, backups and transactions do not cover that content.

P8a2 note: SA-023 is added by P8a2 for the durable daily budget ledger. The
SQLite test proves the SQL logic, not Postgres row locking; it stays `OPEN`
until P9.

| ID | Gate | Assumption | Why SQLite-only | Postgres difference | Impact if wrong | P9 re-test | Status |
|---|---|---|---|---|---|---|---|
| SA-001 | P1 | Integer primary keys autoincrement | SQLite `INTEGER PRIMARY KEY` is an implicit rowid alias | Postgres uses identity/sequence | Tests asserting literal ids break | Insert rows, compare generated ids | OPEN |
| SA-002 | P1 | Timestamps stored as ISO text, no timezone | SQLite has no native timestamp type | `timestamptz`, real zone handling, different precision | Time filters and exports shift by offset | Round-trip a UTC and a local timestamp | OPEN |
| SA-003 | P1 | Booleans stored as 0/1 | SQLite stores integers | Native `boolean` | Raw SQL predicates and serialisation differ | Insert/read true and false, inspect raw value | OPEN |
| SA-004 | P1 | No exact decimal type | SQLite has no `numeric`; values land as REAL or TEXT | `numeric` is exact | Census `cell_value` precision and sums drift | Cast flagged and non-numeric census rows, compare totals | OPEN |
| SA-005 | P1 | JSON held as text (JSON1) | SQLite stores JSON as text | `jsonb` normalises and reorders keys | Evidence payload equality tests fail | Store and compare a nested payload | OPEN |
| SA-006 | P1 | `LIKE` is case-insensitive for ASCII | SQLite default behaviour | Postgres `LIKE` is case-sensitive | Name and brand search returns different rows | Same query with mixed-case input | OPEN |
| SA-007 | P1 | Identifiers keep their case | SQLite does not fold identifiers | Unquoted identifiers fold to lower case | Column/table lookups fail after port | Run schema-summary queries | OPEN |
| SA-008 | P2 | No roles or privileges exist | SQLite has no roles | `app_reader`/`app_writer` roles with grants | Database-level read-only is unproven before P9 | Connect as `app_reader`, attempt writes | OPEN |
| SA-009 | P2 | No statement timeout or read-only transaction | `SET TRANSACTION READ ONLY` and `statement_timeout` are Postgres-only | Both exist and must enforce | Guard behaviour untested at database level | Set timeout, run a long query, expect abort | OPEN |
| SA-010 | P2 | NULLs sort first on ascending order | SQLite default ordering | Postgres sorts NULLs last | `ORDER BY` assertions can flip silently | Same ordering query on both engines | OPEN |
| SA-011 | P2 | Integer division and aggregate coercion differ | SQLite type affinity rules | Postgres has typed arithmetic | Rounded answers differ between engines | Compare `SUM`/`AVG` on identical rows | OPEN |
| SA-012 | P3 | Single writer, no lock semantics | SQLite serialises writers | Postgres row locks and concurrent writers | Worker concurrency assumptions wrong | Concurrent writes from two sessions | OPEN |
| SA-013 | P1 | Schema built with `create_all`, no migrations | Alembic arrives at P9 | Migration history is the source of truth | No upgrade path from P1-P8 schema | Run Alembic upgrade on an empty Postgres | OPEN |
| SA-014 | P2 | sqlglot parses Postgres but SQL runs on SQLite | The executor targets SQLite | Dialect and functions differ | SQL valid to the validator may fail to execute | Execute validator-approved SQL on Postgres | OPEN |
| SA-015 | P2 | No `pg_sleep` or system catalogs | SQLite has neither | Both exist on Postgres | Adversarial cases prove only the validator | Re-run adversarial set against Postgres | OPEN |
| SA-016 | P1 | Foreign keys are off unless a pragma enables them | SQLite default is `foreign_keys=0` per connection | Postgres enforces FKs always | Orphan rows pass locally and fail on port | Remove the pragma and confirm FKs still enforced | OPEN |
| SA-017 | P1 | No native enum or UUID types | SQLite has neither | Postgres has native `enum` and `uuid` | Column types diverge on port | Compare column types and constraint behaviour | OPEN |
| SA-018 | P1 | `VARCHAR(n)` length is not enforced | SQLite ignores declared length | Postgres rejects overlong values | Truncation bugs surface only at P9 | Insert an overlong value and expect rejection | OPEN |
| SA-019 | P1 | `orders.eval_set` holds "prior" or "train" | No SQLite issue; the value set is unverified | Same column, but values must match Instacart's real files | Wrong set split corrupts order counts | VERIFY AT P10 against the downloaded files | OPEN |
| SA-020 | P1 | Enums are CHECK constraints, not native enums | SQLite has no enum type | Postgres could use a native enum | Constraint behaviour differs; "failed" is an addition to the PRD status set | Compare CHECK vs enum, confirm "failed" is accepted | OPEN |
| SA-021 | P5 | Insert-or-ignore uses SQLite's `ON CONFLICT DO NOTHING` | `sqlalchemy.dialects.sqlite` import; Postgres has the same semantics but a different import | P9 needs the Postgres branch and a re-run | Duplicate handling breaks on the port | Load the same fixtures on Postgres twice and compare counts | OPEN |
| SA-022 | P6 | Vector store content lives outside the database | P6 uses an embedded Qdrant folder; SQLite has no vector type | Postgres would need pgvector or a separate service, and local mode has no payload indexes | Store content is not covered by database roles, backup or transactions; D8's index rule is untested | P9/P11 re-check storage, backup and payload indexes against the Docker server | OPEN |
| SA-023 | P8a2 | One conditional UPDATE reserves the day row atomically; the day key is the UTC date, so the ledger resets at 05:30 IST, not midnight IST; the row is seeded with the SQLite `ON CONFLICT (day) DO NOTHING` dialect insert; `NUMERIC(18,6)` holds cost; a process that dies mid-run leaves its reservation in place (over-count, the safe direction) | SQLite serialises writers through its database write lock; the concurrency test proves the SQL logic on SQLite, not Postgres row locking | Postgres uses row-level locks and needs the Postgres insert branch (same pattern as SA-021); `NUMERIC` is exact there; the same conditional UPDATE must be re-tested under concurrent writers | Concurrent requests could over-reserve the shared day cap, or a crash could leak a reservation | Run five concurrent reservations with a cap of three on Postgres and on SQLite; kill a run mid-flight and confirm its reservation remains | OPEN |
