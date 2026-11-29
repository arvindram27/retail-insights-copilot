"""API tests for /health, /ask and the failure paths."""

from __future__ import annotations

import io
import logging
import sqlite3
import sys
from decimal import Decimal

from app.agent.nodes import SCHEMA_SUMMARY
from app.agent.prompts import classify_messages, compose_messages, plan_sql_messages
from app.api.app import create_app
from app.api.deps import utc_day
from app.core.config import Settings
from app.core.logging import JsonFormatter
from app.db.models import BudgetLedger, Run
from app.llm.base import LLMError
from app.llm.fake import FakeProvider, prompt_key
from app.sqlsafe.validator import ValidatedQuery, validate_sql
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.testclient import TestClient

ANSWER_SQL = "SELECT 1 AS one"


class _FailingProvider:
    async def complete(self, messages, schema, *, timeout_s=None):
        raise LLMError("provider failed")

    async def embed(self, texts):
        return []


class _ExplodingProvider:
    async def complete(self, messages, schema, *, timeout_s=None):
        raise RuntimeError("secret internals")

    async def embed(self, texts):
        return []


def _attach_log_handler() -> tuple[io.StringIO, logging.Handler]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.setLevel(logging.INFO)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return stream, handler


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "budget_max_tokens_per_run": 100000,
        "budget_max_cost_usd_per_run": Decimal("1"),
        "budget_max_tokens_per_day": 1000000,
        "budget_max_cost_usd_per_day": Decimal("10"),
        "price_input_usd_per_1k": Decimal("0.001"),
        "price_output_usd_per_1k": Decimal("0.002"),
    }
    values.update(overrides)
    return Settings(**values)


def _script(provider: object, question: str, path: str) -> None:
    fake = provider
    fake.script(prompt_key(classify_messages(question)), {"path": path})
    if path != "data":
        return
    fake.script(prompt_key(plan_sql_messages(question, SCHEMA_SUMMARY)), {"sql": ANSWER_SQL})
    validated = validate_sql(ANSWER_SQL)
    assert isinstance(validated, ValidatedQuery)
    evidence = " ".join([validated.sql, "1", "1"])
    fake.script(
        prompt_key(compose_messages(question, evidence)),
        {"answer": "The query returned 1 rows.", "citations": []},
    )


async def test_health_ok(api_client_factory) -> None:
    _, client = await api_client_factory(_settings(app_env="local"))

    response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_env"] == "local"
    assert body["provider"] == "fake"


async def test_health_has_no_secret(api_client_factory) -> None:
    _, client = await api_client_factory(
        _settings(azure_openai_api_key=SecretStr("sentinel-key-xyz"))
    )

    response = await client.get("/health")

    assert "sentinel-key-xyz" not in response.text


async def test_ask_answered(api_client_factory) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "data")

    response = await client.post("/ask", json={"question": "hello"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["path"] == "data"
    assert "1 rows" in body["answer"]


async def test_ask_creates_run_row(api_client_factory, session: AsyncSession) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "data")

    response = await client.post("/ask", json={"question": "hello"})

    run = await session.get(Run, response.json()["run_id"])

    assert run is not None
    assert run.question == "hello"


async def test_ask_records_usage(api_client_factory, session: AsyncSession) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "data")

    response = await client.post("/ask", json={"question": "hello"})

    run = await session.get(Run, response.json()["run_id"])

    assert run is not None
    assert run.tokens is not None and run.tokens > 0
    assert run.cost_est is not None
    assert run.latency_ms is not None


async def test_ask_stores_evidence(api_client_factory) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "data")

    response = await client.post("/ask", json={"question": "hello"})

    assert response.json()["evidence"][0]["kind"] == "sql"


async def test_ask_path_taken_is_data(api_client_factory, session: AsyncSession) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "data")

    response = await client.post("/ask", json={"question": "hello"})

    run = await session.get(Run, response.json()["run_id"])

    assert run is not None
    assert run.path_taken == "data"


async def test_ask_empty_question_422(api_client) -> None:
    response = await api_client.post("/ask", json={"question": ""})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_ask_too_long_question_422(api_client) -> None:
    response = await api_client.post("/ask", json={"question": "x" * 2001})

    assert response.status_code == 422


async def test_ask_zero_cap_refused(api_client_factory) -> None:
    _, client = await api_client_factory(_settings(budget_max_tokens_per_run=0))

    response = await client.post("/ask", json={"question": "hello"})

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "refused"
    assert "Budget" in body["answer"]


async def test_ask_refusal_writes_run_row(
    api_client_factory,
    session: AsyncSession,
) -> None:
    _, client = await api_client_factory(_settings(budget_max_tokens_per_run=0))

    response = await client.post("/ask", json={"question": "hello"})

    run = await session.get(Run, response.json()["run_id"])

    assert run is not None
    assert run.status == "refused"
    assert run.tokens == 0


async def test_ask_day_cap_refused(api_client_factory, session: AsyncSession) -> None:
    seeded = BudgetLedger(day=utc_day(), tokens=1000, cost_usd=Decimal("0"))
    session.add(seeded)
    await session.commit()

    _, client = await api_client_factory(_settings(budget_max_tokens_per_day=1000))

    response = await client.post("/ask", json={"question": "hello"})

    assert response.json()["status"] == "refused"


async def test_ask_refusal_has_no_answer(api_client_factory) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "out_of_scope")

    response = await client.post("/ask", json={"question": "hello"})

    body = response.json()
    assert body["status"] == "refused"
    assert "cannot answer" in body["answer"]


async def test_ask_provider_error_failed(api_client_factory) -> None:
    app, client = await api_client_factory()
    app.state.provider = _FailingProvider()

    response = await client.post("/ask", json={"question": "hello"})

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "failed"


async def test_ask_unexpected_error_500(api_client_factory) -> None:
    app, client = await api_client_factory(raise_app_exceptions=False)
    app.state.provider = _ExplodingProvider()

    response = await client.post("/ask", json={"question": "hello"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"


async def test_ask_500_has_no_stack_trace(api_client_factory) -> None:
    app, client = await api_client_factory(raise_app_exceptions=False)
    app.state.provider = _ExplodingProvider()

    response = await client.post("/ask", json={"question": "hello"})

    assert "Traceback" not in response.text
    assert "secret internals" not in response.text


async def test_validation_error_envelope(api_client) -> None:
    response = await api_client.post("/ask", json={"question": ""})

    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) >= {"code", "message"}


async def test_oversized_body_413(api_client) -> None:
    response = await api_client.post("/ask", content=b"x" * (70 * 1024))

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


async def test_no_secret_in_response_or_row(
    api_client_factory,
    session: AsyncSession,
) -> None:
    app, client = await api_client_factory(
        _settings(azure_openai_api_key=SecretStr("sentinel-key-xyz"))
    )
    _script(app.state.provider, "hello", "data")

    response = await client.post("/ask", json={"question": "hello"})
    run = await session.get(Run, response.json()["run_id"])

    assert "sentinel-key-xyz" not in response.text
    assert run is not None
    assert "sentinel-key-xyz" not in str(run.answer)
    assert "sentinel-key-xyz" not in str(run.sources)


async def test_question_not_in_logs(api_client_factory) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "confidential-question-text", "data")
    stream, handler = _attach_log_handler()
    try:
        await client.post("/ask", json={"question": "confidential-question-text"})
    finally:
        logging.getLogger().removeHandler(handler)

    assert "confidential-question-text" not in stream.getvalue()


async def test_log_has_run_id(api_client_factory) -> None:
    app, client = await api_client_factory()
    _script(app.state.provider, "hello", "data")
    stream, handler = _attach_log_handler()
    try:
        response = await client.post("/ask", json={"question": "hello"})
    finally:
        logging.getLogger().removeHandler(handler)

    run_id = response.json()["run_id"]
    assert f'"run_id": "{run_id}"' in stream.getvalue()


async def test_provider_is_fake(api_client_factory) -> None:
    app, _ = await api_client_factory()

    assert isinstance(app.state.provider, FakeProvider)


async def test_no_openai_import(api_client_factory) -> None:
    await api_client_factory()

    assert "openai" not in sys.modules


def test_lifespan_creates_tables_and_disposes(tmp_path) -> None:
    db_path = tmp_path / "life.db"
    url = f"sqlite+aiosqlite:///{db_path.as_posix()}"
    app = create_app(settings=Settings(_env_file=None, database_url=url))

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    with sqlite3.connect(db_path) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}

    assert "products" in names
    assert "runs" in names
