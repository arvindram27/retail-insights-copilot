"""Async engine and session factory.

P1-P8 target a temporary SQLite file. At P9 the URL becomes Postgres and
create_all is replaced by Alembic; the engine and session API stay the same.
"""

from __future__ import annotations

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def create_engine(url: str) -> AsyncEngine:
    """Create an async engine, enabling foreign keys for SQLite URLs."""
    engine = create_async_engine(url, future=True)

    if url.startswith("sqlite"):

        @event.listens_for(engine.sync_engine, "connect")
        def _enable_foreign_keys(dbapi_connection: object, _record: object) -> None:
            # SQLite disables foreign keys per connection by default (SA-016).
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Session factory with expire_on_commit disabled (Project Document D10)."""
    return async_sessionmaker(engine, expire_on_commit=False)
