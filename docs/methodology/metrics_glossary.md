# Metrics and glossary

Short definitions for the terms used across the project.

## Catalogue

The product dimension: one row per product, with a name, an aisle and a
department. It answers "what is this product", never "how much did it sell".

## Transaction

One order and its line items. Transaction questions count or sum orders; they
never read catalogue text as a number.

## Series

A Census time series identified by a code and a category. A series is monthly,
and each value belongs to one month and one seasonal adjustment.

## Seasonally adjusted

A value that has been adjusted for recurring seasonal patterns. The database
stores the flag, because adjusted and unadjusted values for the same month are
different numbers and must not be mixed.

## Eval set

The split marker on an order, either `prior` or `train`. It exists so the two
sets do not double-count. Whether any other values appear is not verified
against the real files (P10).

## Cell value and error data

The Census value arrives as text and may be a number or a suppression flag. A
numeric value is stored as a number; a flag is stored in the error column with
the value left empty. The exact flag set is not yet verified against the real
files (P12).

## Chunk

A retrieval unit: a heading plus a bounded piece of document text, with a stable
identifier and a content hash. A chunk is citable; a whole document is not.

## Citation key

The identifier an answer cites. A cited key must exist in the chunks retrieved
for that question; an answer that cites anything else is rejected.

## Ingestion counts

`rows_in`, `rows_loaded` and `rows_rejected` for one file, which must satisfy
`rows_in = rows_loaded + rows_rejected`.

## Run

One question through the API, with its path, answer, evidence, usage and timing
recorded in the runs table.
