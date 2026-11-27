# Retail Insights Copilot

An async FastAPI and LangGraph service that answers plain-English questions over
standardized retail data, with the SQL shown, a measured accuracy score, and
evidence attached to every answer.

Status: **P0 skeleton only.** No service runs and no data is included. Setup is
a project-local .venv; run the checks with python -m pytest. This repository
currently holds configuration, logging, the CI definition and the project rules.

## P0 scope

- `pyproject.toml`, pinned runtime and dev requirements
- `app/core/config.py` - typed settings, loaded once
- `app/core/logging.py` - one JSON log line per event, carrying `run_id`
- `.env.example` - variable names only, every value blank
- `README.md` and `docs/sqlite-assumptions.md`
- `.github/workflows/ci.yml` - lint, format check, smoke tests
- `tests/test_smoke.py` - import, settings defaults, log shape

Not in P0: FastAPI routes, database models, any model call, any container.

## Confirmed decisions

- **Provider: Azure OpenAI.** Access, deployment names, embedding model and the
  key route are still **OPEN**. Nothing is provisioned, no key is used, no call
  is made, and no spend is approved. `OPENAI_API_KEY` is not used anywhere.
- **Golden set:** written at the start of P7, with 20% held out and frozen by
  hash before P8 scores it.
- **Vector store:** Qdrant in local mode from P6, with Chroma as fallback.
  Qdrant local mode is still **VERIFY AT P6**.
- **Temporary database:** P1-P8 run on temporary SQLite databases. Every
  SQLite-only assumption is recorded in `docs/sqlite-assumptions.md` and
  re-tested on Postgres at P9.

## Continuous integration

The workflow is committed but **has not been run**. There is no remote and no
push in this stage, so GitHub Actions has not executed it. Do not describe CI
as green until the workflow has actually run.

## Limits

This is a portfolio project on public data. Instacart data is from 2017. Census
data is US only and category level. There are no current supermarket prices and
no scan data of the kind NielsenIQ sells. Instacart and Open Food Facts are not
joined by key (no shared barcode). No accuracy figure is claimed before P15.

## Licences and limits (P0: no data is included in this repository)

```text
Source                  Licence as recorded            Status
----------------------  -----------------------------  ---------------------------------------
Open Food Facts         ODbL (credit required; any     Confirmed only from PRD section 5.
                        merged database must stay      Exact version and wording NOT verified
                        open)                          against the licence page.

Instacart Market        Kaggle dataset, non-commercial Confirmed only from PRD section 5.
Basket Analysis         use, attribution required,     Exact terms NOT verified; must be
                        raw files not redistributable  re-read on Kaggle before use.

US Census MRTS          US government public data,     Confirmed only from PRD section 5.
                        US only, category level        Public-domain status NOT stated in
                                                       either document.

Qdrant                  Apache 2.0                     Recorded by version only; the
(qdrant-client)                                        licence page is NOT re-read yet.
                                                       Confirm at P15.

Unverified means: not checked against the source licence page in this plan.
Every row must be re-read at P10 (before load) and again at P15 (before publish),
per PRD section 5 and section 14.
```

All fixtures in `tests/fixtures/` are synthetic: invented ids and names, with no
row copied from Instacart, Open Food Facts or the Census. The ODbL and Instacart
terms still apply to any future real load, and no real data is committed here.

The documents committed under `docs/methodology/` are original text written for
this project. Licences of transitive packages are reviewed at P15.

## The agent

The agent runs on the fake provider, so it proves routing, evidence, grounding,
refusal and approval wiring — not answer quality. Quality is measured at P8 and,
for the real model, P8b.

The checkpointer is in memory only, so a pending approval is lost on restart and
`/approve` then answers 409. `/approve` has no login and is for local use only.
Budget caps default to 0, so `/ask` refuses until caps are set in `.env`.

## Layout

```text
app/core/                  settings and logging
docs/sqlite-assumptions.md SQLite-only assumptions, owned by P1, cleared at P9
tests/                     smoke tests
.github/workflows/ci.yml   lint, format check, pytest
```
