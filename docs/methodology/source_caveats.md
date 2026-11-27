# Source caveats

The project uses three public sources. Each has limits that must be stated
wherever results are described.

## Open Food Facts

The catalogue sample comes from Open Food Facts under the Open Database Licence.
Credit is required. If the data is merged into another database, that combined
database must stay open. A custom User-Agent and polite pacing are required.

Only a small sample is loaded, so it does not represent the full catalogue. The
field names and the exact file layout are not yet verified against the real
files (P10).

## Instacart Market Basket Analysis

The transaction data is published on Kaggle under non-commercial terms with
attribution. Raw files are never committed to this repository; each user
downloads with their own token.

The data is from 2017 and must never be described as current. Product names
carry no barcode, so they do not join to Open Food Facts by key. The column
layout and file names are not yet verified against the real files (P10).

## US Census Monthly Retail Trade Survey

The external trend series is US government public data. It is US only and at
category level, so it cannot be tied to individual products. Values can carry
suppression or disclosure flags; the raw flag is kept beside the value.

The exact flag markers and the API variable layout are not yet verified against
the real files (P12).

## What is not available

There are no free current supermarket prices and no scan data of the kind
NielsenIQ sells. No accuracy figure is claimed before the evaluation gate, and
no figure is claimed here at all.
