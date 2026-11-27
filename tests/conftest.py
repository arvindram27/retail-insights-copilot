"""Per-test disposable SQLite database fixtures.

The database file lives inside pytest's tmp_path, never in the repo. pytest
removes tmp_path itself; this module contains no deletion step.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest_asyncio
from app.db.models import Base
from app.db.session import create_engine, create_session_factory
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
