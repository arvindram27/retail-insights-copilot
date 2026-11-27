"""Per-test disposable SQLite database fixtures.

The database file lives inside pytest's tmp_path, never in the repo. pytest
removes tmp_path itself; this module contains no deletion step.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from decimal import Decimal

import pytest_asyncio
from app.agent.prompts import classify_messages, compose_messages
from app.api.app import create_app
from app.core.config import Settings
from app.db.models import Base
from app.db.session import create_engine, create_session_factory
from app.llm.factory import build_provider
from app.llm.fake import FakeProvider, prompt_key
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


@pytest_asyncio.fixture
async def engine(tmp_path) -> AsyncIterator[AsyncEngine]:
    """A fresh temporary database per test, disposed afterwards."""
    url = f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
    engine = create_engine(url)
    try:
        yield engine
    finally:
        # Dispose so Windows releases the file handle (fix F3).
        await engine.dispose()


@pytest_asyncio.fixture
async def schema(engine: AsyncEngine) -> AsyncEngine:
    """Create all eight tables in the temporary database."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine


@pytest_asyncio.fixture
async def session(schema: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A session bound to the temporary database."""
    factory = create_session_factory(schema)
    async with factory() as session:
        yield session


def default_settings() -> Settings:
    """Settings for API tests: caps allow a run, prices make cost non-zero."""
    return Settings(
        _env_file=None,
        budget_max_tokens_per_run=100000,
        budget_max_cost_usd_per_run=Decimal("1"),
        budget_max_tokens_per_day=1000000,
        budget_max_cost_usd_per_day=Decimal("10"),
        price_input_usd_per_1k=Decimal("0.001"),
        price_output_usd_per_1k=Decimal("0.002"),
    )


@pytest_asyncio.fixture
async def api_client_factory(
    schema: AsyncEngine,
) -> AsyncIterator[Callable[..., Awaitable[tuple[FastAPI, AsyncClient]]]]:
    """Build an app bound to the temp database without running the lifespan."""
    clients: list[AsyncClient] = []

    async def factory(
        settings: Settings | None = None,
        *,
        raise_app_exceptions: bool = True,
    ) -> tuple[FastAPI, AsyncClient]:
        app = create_app(settings=settings or default_settings())
        app.state.engine = schema
        app.state.session_factory = create_session_factory(schema)
        provider = build_provider(app.state.settings)
        app.state.provider = provider
        app.state.checkpointer = MemorySaver()
        app.state.vector_store = None
        client = AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions),
            base_url="http://test",
        )
        clients.append(client)
        return app, client

    try:
        yield factory
    finally:
        for client in clients:
            await client.aclose()


@pytest_asyncio.fixture
async def api_client(api_client_factory) -> AsyncClient:
    _, client = await api_client_factory()
    return client


def script_route(provider: FakeProvider, question: str, path: str) -> None:
    """Make a fake provider classify one question deterministically."""
    provider.script(prompt_key(classify_messages(question)), {"path": path})


def script_compose(
    provider: FakeProvider,
    question: str,
    evidence: str,
    answer: str,
    citations: list[str] | None = None,
) -> None:
    """Make a fake provider compose one answer for a known evidence text."""
    payload = {"answer": answer, "citations": citations or []}
    provider.script(prompt_key(compose_messages(question, evidence)), payload)
