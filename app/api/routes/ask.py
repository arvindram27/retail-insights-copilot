"""POST /ask: create a run, check the budget, run the stub, record the result."""

from __future__ import annotations

import logging
import time
import uuid
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_budget, get_provider, get_session
from app.api.schemas import AskRequest, AskResponse, Evidence, RefusalInfo, RunStatus
from app.api.stub import STUB_SOURCES, run_stub
from app.core.config import Settings
from app.core.logging import run_id_var
from app.db.models import Run
from app.llm.base import LLMError, LLMProvider
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetExceeded

router = APIRouter()
logger = logging.getLogger("app.ask")


@router.post("/ask", response_model=AskResponse)
async def ask(
    payload: AskRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    budget: Annotated[BudgetBank, Depends(get_budget)],
    provider: Annotated[LLMProvider, Depends(get_provider)],
) -> AskResponse:
    run_id = uuid.uuid4().hex
    token = run_id_var.set(run_id)
    started = time.perf_counter()
    try:
        run = Run(run_id=run_id, question=payload.question)
        session.add(run)
        await session.commit()

        wrapped = BudgetedProvider(
            provider,
            budget,
            request_timeout_s=settings.llm_request_timeout_s,
            max_output_tokens=settings.llm_max_output_tokens,
        )

        status: RunStatus = "failed"
        answer: str | None = None
        refusal: RefusalInfo | None = None
        tokens = 0
        cost = Decimal("0")

        try:
            completion = await run_stub(wrapped)
        except BudgetExceeded as error:
            status = "refused"
            refusal = RefusalInfo(code="BUDGET_EXCEEDED", reason=str(error))
        except LLMError:
            status = "failed"
            refusal = RefusalInfo(code="PROVIDER_ERROR", reason="the provider failed")
        else:
            status = "answered"
            answer = completion.parsed.text
            snapshot = budget.snapshot()
            tokens = snapshot["run_tokens"]
            cost = snapshot["run_cost_usd"]

        latency_ms = int((time.perf_counter() - started) * 1000)
        run.status = status
        run.answer = answer
        run.sources = list(STUB_SOURCES)
        run.tokens = tokens
        run.cost_est = cost
        run.latency_ms = latency_ms
        await session.commit()

        logger.info("ask completed", extra={"status": status, "latency_ms": latency_ms})

        return AskResponse(
            run_id=run_id,
            status=status,
            answer=answer,
            path=None,
            evidence=[Evidence(**item) for item in STUB_SOURCES],
            refusal=refusal,
            tokens=tokens,
            cost_est=cost,
            latency_ms=latency_ms,
        )
    finally:
        run_id_var.reset(token)
