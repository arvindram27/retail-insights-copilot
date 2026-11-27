"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langgraph.checkpoint.memory import MemorySaver
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.deps import resolve_database_url
from app.api.routes.ask import router as ask_router
from app.api.routes.runs import router as runs_router
from app.api.schemas import ErrorBody, ErrorResponse, HealthResponse
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, run_id_var
from app.db.models import Base
from app.db.session import create_engine, create_session_factory
from app.llm.factory import build_provider

MAX_BODY_BYTES = 64 * 1024


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message))
    return JSONResponse(status_code=status_code, content=body.model_dump())


class RequestMiddleware:
    """Pure ASGI middleware: body limit and one log line per request.

    A chunked body without Content-Length is limited only by AskRequest's
    max_length, which is acceptable for a loopback API.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        length = 0
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                length = int(value)
                break
        if length > MAX_BODY_BYTES:
            response = _error_response(413, "PAYLOAD_TOO_LARGE", "request body is too large")
            await response(scope, receive, send)
            return

        token = run_id_var.set(uuid.uuid4().hex)
        status_code = 0
        started = time.perf_counter()

        async def send_wrapper(message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = int((time.perf_counter() - started) * 1000)
            logging.getLogger("app.request").info(
                "request",
                extra={
                    "method": scope.get("method"),
                    "path": scope.get("path"),
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
            run_id_var.reset(token)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    configure_logging(settings.log_level)
    url = resolve_database_url(settings)
    engine = create_engine(url)
    if url.startswith("sqlite"):
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    provider = build_provider(settings)
    app.state.provider = provider
    app.state.checkpointer = MemorySaver()
    app.state.vector_store = None
    try:
        yield
    finally:
        await engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Retail Insights Copilot", version="0.4.0", lifespan=lifespan)
    app.state.settings = settings or get_settings()
    app.add_middleware(RequestMiddleware)
    app.include_router(ask_router)
    app.include_router(runs_router)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        current: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            app_env=current.app_env,
            provider=current.llm_provider,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", "request validation failed")

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else "HTTP_ERROR"
        return _error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unhandled_handler(_request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("app.error").error(
            "unhandled error: %s",
            type(exc).__name__,
            exc_info=exc,
        )
        return _error_response(500, "INTERNAL_ERROR", "an unexpected error occurred")

    return app
