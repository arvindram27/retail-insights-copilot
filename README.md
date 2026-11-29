<p align="center">
  <img src="docs/assets/retail-insights-copilot-banner.jpg" alt="Retail Insights Copilot: Python, FastAPI, LangGraph workflow" width="100%">
</p>

# Retail Insights Copilot
Ask a retail question in plain English and get an answer with the evidence it was checked against.
## What problem it solves
Retail data is spread across public files, and a language model can sound confident while being wrong. This project shows a small, inspectable path from a question to a checked answer. Data questions become a guarded SQL query. Methodology questions use cited document chunks. Trend questions use Census series. The code checks the query, checks the answer against the evidence, and records the cost. This is a portfolio project, honest about what is built and what is still planned.

## What works today
- A local JSON API with `/health`, `/ask`, `/approve/{id}`, `/runs` and `/runs/{id}`.
- A LangGraph workflow that routes each question to one of four paths: retail data, methodology documents, Census trend or a refusal.
- A read-only SQL guard that lets only a single `SELECT` over allowlisted tables through, blocks private tables and caps the rows returned.
- Evidence references on answered runs: the SQL for data answers, cited chunk ids for document answers and series codes for trend answers. The result rows are used for the check but are not returned.
- A grounding check: every number in the answer must appear in the evidence. Document citations must match the chunks retrieved for that question.
- A daily budget ledger on SQLite with atomic reservations, plus per-run and per-call caps. Caps default to 0, which means deny.
- An approval gate for saving a report, a runs history, a 50-question fake-provider evaluation harness and a small capped live check.
- Public-data loaders for Instacart, Open Food Facts and the US Census, and a local Qdrant store for the methodology documents.

Two limits are worth knowing up front. Document retrieval is built and tested in the harness, but the API starts with no vector store and refuses document questions. The default provider is the fake provider, which has no live script; the tests and evaluation harness script it. A real provider is opt-in. The offline dry run is the demo, not a live question box.
## How it works in 60 seconds
On a data question, the model classifies the question, plans a SQL query and writes the answer. The code checks the SQL, runs it read-only, grounds the answer in the evidence and records the cost. A refusal is a valid outcome when the guard or a check says no.
```mermaid
flowchart TD
  Q["Question"] --> C["Classify<br/>(model call)"]
  C -->|"retail data"| P["Plan SQL<br/>(model call)"]
  P --> G{"Read-only<br/>SQL guard"}
  G -->|"refused"| R["Refuse with a reason"]
  G -->|"accepted"| X["Run the query"]
  X --> A["Compose from evidence<br/>(model call)"]
  C -->|"methodology docs"| D["Retrieve chunks"] --> A
  C -->|"Census trend"| T["Read the series"] --> A
  C -->|"off topic"| R
  A --> K{"Grounded and<br/>cited?"}
  K -->|"no"| R
  K -->|"yes"| E["Answer + evidence<br/>SQL, chunk or series"]
  E --> L["Record tokens and cost"]
  E --> H{"Action?"}
  H -->|"save report"| AP["Human approval"] --> F["Write report"]
  H -->|"none"| Z["Return to caller"]
  F --> Z
  AP -.-> DUR["Durable checkpoints<br/>(planned)"]
  classDef core fill:#F6E7C8,stroke:#6B1F2A,color:#3B1F24,stroke-width:2px;
  classDef built fill:#E8F1EA,stroke:#2F6B4F,color:#1F3D2E,stroke-width:2px;
  classDef model fill:#F4E3B2,stroke:#C9A227,color:#3B1F24,stroke-width:2px;
  classDef planned fill:#F3F4F6,stroke:#6B7280,color:#374151,stroke-width:2px,stroke-dasharray: 5 5;
  class Q,E,Z core;
  class G,X,D,T,L,H,AP,F,R,K built;
  class C,P,A model;
  class DUR planned;
```
Note under the diagram: document retrieval is built and tested in the harness, but the API currently starts with no vector store and refuses document questions. Wiring the local store into the API is planned. The default fake provider has no live script, so the tests, evaluation harness and dry run are the offline demo.

## Architecture at a glance
The service is a FastAPI API in front of a LangGraph workflow. Data questions go through the guard and the SQLite database. Document questions use the local Qdrant store in the harness. Trend questions read Census rows. The budget ledger records the day's spend. The evaluation harness runs the same graph with a scripted provider.
```mermaid
flowchart TB
  Q["Plain-English question"] --> API["FastAPI API<br/>/ask, /approve, /runs"]
  API --> G["LangGraph workflow"]
  G --> C["Classify<br/>(model call)"]
  C --> D{"Path"}
  D -->|"retail data"| P["Plan SQL<br/>(model call)"]
  P --> V{"Read-only SQL guard"}
  V -->|"refuse"| R["Refusal with a reason"]
  V -->|"accept"| X["Run the query"]
  X --> A["Compose answer<br/>(model call)"]
  D -->|"methodology docs"| S["Retrieve chunks<br/>(local Qdrant)"]
  D -->|"Census trend"| T["Read the series"]
  D -->|"off topic"| R
  S --> A
  T --> A
  A --> E["Answer + evidence refs"]
  E --> L["Budget ledger<br/>daily reserve and settle"]
  API --> L
  API --> AP["Approval gate"]
  AP --> RPT["Report file"]
  X --> DB[("SQLite<br/>9 tables")]
  LD["Loaders<br/>public datasets"] --> DB
  S --> QD[("Qdrant local")]
  A --> M["Fake provider (default)<br/>or OpenAI direct (opt-in)"]
  H["Eval harness<br/>50 frozen questions"] --> DB
  H --> QD
  L --> DB
  PG[("Postgres<br/>(planned)")] -.-> DB
  DK["Docker<br/>(planned)"] -.-> API
  DUR["Durable checkpoints<br/>(planned)"] -.-> AP
  VW["Wire the vector store<br/>into the API (planned)"] -.-> S
  AZ["Azure OpenAI<br/>(planned)"] -.-> A
  classDef core fill:#F6E7C8,stroke:#6B1F2A,color:#3B1F24,stroke-width:2px;
  classDef built fill:#E8F1EA,stroke:#2F6B4F,color:#1F3D2E,stroke-width:2px;
  classDef model fill:#F4E3B2,stroke:#C9A227,color:#3B1F24,stroke-width:2px;
  classDef planned fill:#F3F4F6,stroke:#6B7280,color:#374151,stroke-width:2px,stroke-dasharray: 5 5;
  class Q,API,E core;
  class G,D,V,X,S,T,L,DB,LD,QD,H,R,AP,RPT built;
  class C,P,A,M model;
  class PG,DK,DUR,VW,AZ planned;
```
Legend: green solid boxes are built today, gold boxes are model calls, cream boxes are the main path, and grey dashed boxes are planned and not built. The dashed style also marks planned items, so the meaning does not depend on colour alone.

## Data model
The database has nine SQLite tables. The keys and main relationships are below. The full column list is in `app/db/models.py`. Postgres, migrations and Docker are planned.
```mermaid
erDiagram
  PRODUCTS {
    integer product_id PK
    text name
    text aisle
    text department
  }
  ORDERS {
    integer order_id PK
    integer user_id
    integer order_number
    integer dow
    integer hour
    integer days_since_prior
    text eval_set
  }
  ORDER_ITEMS {
    integer order_id PK
    integer product_id PK
    integer add_to_cart_order
    boolean reordered
  }
  OFF_PRODUCTS {
    text barcode PK
    text name
    text brands
    text categories
    text nutriscore
    text ingredients_text
    datetime fetched_at
  }
  CENSUS_SALES {
    text series_code PK
    date period PK
    boolean seasonally_adj PK
    text category
    numeric value_usd_millions
    text error_data
    datetime loaded_at
  }
  INGEST_LOG {
    text message_id PK
    text source
    text status
    integer rows_in
    integer rows_loaded
    integer rows_rejected
    text error
  }
  RUNS {
    text run_id PK
    text question
    text path_taken
    text sql_text
    json sources
    text answer
    text status
    integer tokens
    numeric cost_est
    integer latency_ms
    datetime created_at
  }
  APPROVALS {
    text approval_id PK
    text run_id FK
    text action
    json payload
    text status
    datetime decided_at
    datetime created_at
  }
  BUDGET_LEDGER {
    date day PK
    integer tokens
    numeric cost_usd
  }
  ORDERS ||--o{ ORDER_ITEMS : contains
  PRODUCTS ||--o{ ORDER_ITEMS : appears_in
  RUNS ||--o{ APPROVALS : requests
```
SQLite stores booleans as 0 or 1 and JSON as text. This is the logical model. The written data dictionary still lists eight tables and is queued for a separate refresh.

## Safety and cost
### Read-only SQL guard
The guard parses the proposed SQL, checks that it is one read-only statement, checks the tables and columns, blocks private tables, and caps the row limit. It runs before the database sees the query. A refusal is returned to the caller with a reason.
```mermaid
flowchart LR
  S["Proposed SQL"] --> P{"One SELECT?"}
  P -->|"no"| N["Refuse"]
  P -->|"yes"| T{"Allowlisted tables?"}
  T -->|"no"| N
  T -->|"yes"| F{"Allowed functions?"}
  F -->|"no"| N
  F -->|"yes"| C{"Known columns?"}
  C -->|"no"| N
  C -->|"yes"| L{"LIMIT within cap?"}
  L -->|"no"| CAP["Cap the LIMIT"]
  L -->|"yes"| OK["Run read-only"]
  CAP --> OK
  classDef built fill:#E8F1EA,stroke:#2F6B4F,color:#1F3D2E,stroke-width:2px;
  classDef core fill:#F6E7C8,stroke:#6B1F2A,color:#3B1F24,stroke-width:2px;
  class S,OK core;
  class P,T,F,C,L,CAP,N built;
```
The guard is validator-level today. Database roles and statement timeouts are planned.
### Evidence with the answer
Every answered response carries evidence references: the SQL for data answers, cited chunk ids for document answers and series codes for trend answers. The result rows are used to check the answer but are not returned. The `/runs/{id}` view shows the SQL, the evidence references and the answer. It does not show rows. Every number in the answer must appear in the evidence, and a document citation must match a chunk retrieved for that question. A model that invents a number or a citation is refused. This is a check against the evidence, not a promise that the answer is correct about the world.

### Hard cost caps
The price book is configuration. A budget bank checks the per-call and per-run estimates. A daily ledger in SQLite reserves the estimate before a request and settles it to the actual usage afterward. Caps default to 0, which means deny. The live check uses a small cap and a hard call limit.

## Tech stack
| Layer | Built with | Status |
|---|---|---|
| Language | Python 3.13 | Built |
| API | FastAPI, Pydantic | Built |
| Workflow | LangGraph | Built |
| SQL checking | sqlglot | Built |
| Database | SQLAlchemy 2, SQLite via aiosqlite | Built; Postgres planned |
| Documents | Qdrant local mode | Built; API wiring planned |
| Providers | Fake provider, OpenAI direct | Built; Azure planned |
| Costs | In-process caps and SQLite ledger | Built |
| Tests | pytest, pytest-asyncio | Built |
| Lint and format | Ruff | Built |
| Deployment | Docker | Planned |

## Repository map
```text
app/api/        FastAPI routes and request wiring
app/agent/      LangGraph workflow, prompts, grounding and approvals
app/sqlsafe/    read-only SQL guard and executor
app/llm/        provider adapters, fake provider and budget bank
app/rag/        local document store and retrieval
app/db/         SQLAlchemy models and SQLite session
app/loaders/    public dataset loaders
eval/           frozen questions and evaluation harness
tests/          364 tests
docs/           methodology, banner and engineering notes
```

## Run it locally
Python 3.13 is recommended. From the project root in PowerShell:
```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m eval.run_eval
python -m eval.live_check --dry-run
```
The dry run is the offline demo. It seeds synthetic fixtures, runs the workflow with a scripted provider and prints a small table of questions, calls, token estimates and guard results. It does not need a key and it does not use the network.
To start the API:
```text
python -m uvicorn app.api.app:create_app --factory --port 8000
```
The API is a thin local wrapper, not a web UI. It needs budget caps in `.env`, a loaded database and a configured provider before it can answer a data question; caps default to 0. It starts with no vector store, so document questions are refused there. The default provider is the fake provider, which has no live script. No real data is included. A real provider is opt-in through `.env`; check the provider price page first. The live check is optional and capped, and it is a plumbing check, not an accuracy benchmark.

## Tests and evaluation
There are 364 tests. They cover the API routes, graph routing, the SQL guard, the executor, the loaders, document retrieval, the budget ledger, the evaluation harness and the OpenAI adapter with mocks.
The evaluation harness runs 50 frozen questions, with 10 held out, using a scripted fake provider. It checks routing, SQL, refusals, grounding and citations. This is a plumbing check, not an accuracy benchmark. Fault mode deliberately breaks eight answers and expects exactly those eight to fail. The live check is small and capped; it checks plumbing and cost, not quality. There is no accuracy figure in this README. The fake harness proves the wiring and the checks. A quality evaluation against a real model is still ahead.

The deterministic v2 suite adds 100 code-checked questions: the original 50 plus 50 dev questions for SQL joins, documents, trends, refusals and approvals. The original 10 holdout questions stay frozen. The suite uses the fake provider, writes reports to a temporary directory and adds no API cost. Its checks are plumbing and code rules, not model quality.

## Results
| Suite | Provider | Date (UTC) | Commit | Questions | Passed | Cost USD | What this row does not prove |
|---|---|---|---|---|---|---|---|
| golden v1 (legacy) | fake | 2026-11-29 | 81784f1 | 50 | 50 | 0.00 | Plumbing and scorer only; fake document hit rate is chance level; no model quality |
| golden v2 (code checks) | fake | not run | pending | 100 | not measured | 0.00 | Not run yet; deterministic code checks only; no semantic answer quality |
| live smoke | OpenAI (model not recorded) | not run | pending | 4 | not measured | not measured | Not run yet; tiny plumbing, token and cost sample; no accuracy |
| judge trial | OpenAI judge (not selected) | not run | pending | 30 | not measured | not measured | Not run yet; requires human calibration; not accuracy |

Fake-provider rows are plumbing proof only. No accuracy claim is made without a measured row. A blank or pending number is not a result.

How to read a row: the question count is the number of records exercised; the passed count is the measured result; the cost is the measured provider cost; the limits column says exactly what the row cannot prove.

Run the v2 suite locally with:

```text
python -m eval.run_suite
```

The suite uses the fake provider, needs no key and writes its report to a temporary folder.

## Status and roadmap
Built today:
- The local API, the LangGraph workflow, the guard, the executor and the runs history.
- Nine SQLite tables, public-data loaders and a local Qdrant store.
- The fake provider, the opt-in OpenAI direct adapter, the budget bank and the daily ledger.
- The approval gate, report writing, the 50-question harness and 364 tests.

Planned, not built:
- Postgres, migrations and Docker.
- Azure OpenAI integration. The current live adapter is OpenAI direct.
- Wiring the local vector store into the API so document questions work there.
- Durable checkpoints and a login for `/approve`. The current checkpointer is in memory, so pending approvals do not survive a restart. `/approve` has no login.
- A real-data load and licence checks, a quality evaluation, the first GitHub push and the first CI run. The CI workflow is committed but has never run.

## Limits and data
This is a portfolio project on public data.
- Instacart data is from 2017. It must never be described as current.
- Census data is US only and category level. It cannot be tied to individual products.
- There are no current supermarket prices and no scan data of the kind NielsenIQ sells.
- Instacart product names carry no barcode, so they do not join to Open Food Facts by key.
- No real data is committed. The fixtures are synthetic.
- There is no web UI. The API is a local JSON service.
- The written data dictionary is one table behind and will be refreshed separately.
- No accuracy claim is made here.

## What I built here
- I built a small service that turns a plain-English retail question into a guarded SQL query, a checked answer and an evidence trail.
- I built the read-only guard, the grounding and citation checks, and the approval gate, and learned to treat model output as untrusted.
- I built a durable daily budget ledger and a capped live check, and learned to separate plumbing from accuracy.
- I kept the scope honest: public data, synthetic fixtures, no UI and no accuracy claim yet.

## Credits
This project uses three public data sources. The terms below are the recorded understanding, not verified licence advice.
- Open Food Facts: Open Database Licence (ODbL). Credit is required, and a merged database must stay open.
- Instacart Market Basket Analysis: Kaggle dataset under non-commercial terms with attribution. Raw files are not redistributable.
- US Census Monthly Retail Trade Survey: US government public data, US only and category level.

Terms will be re-checked before any real data load. See [source caveats](docs/methodology/source_caveats.md) for the fuller notes.
