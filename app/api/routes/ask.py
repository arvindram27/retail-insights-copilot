"""POST /ask and POST /approve/{approval_id}: run the agent graph."""

from __future__ import annotations

import logging
import time
import uuid
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent import approvals
from app.agent.graph import GraphDeps, resume_agent, run_agent
from app.agent.state import AgentState
from app.api.deps import (
    BudgetReservation,
    estimate_usage,
    get_app_settings,
    get_budget,
    get_provider,
    get_session,
    release_budget,
    reserve_budget,
    settle_budget,
)
from app.api.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    AskRequest,
    AskResponse,
    Evidence,
    RefusalInfo,
    RunStatus,
)
from app.core.config import Settings
from app.core.logging import run_id_var
from app.db.models import Run
from app.llm.base import LLMError, LLMProvider
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetExceeded

router = APIRouter()
logger = logging.getLogger("app.ask")


def _deps(
    request: Request,
    session: AsyncSession,
    settings: Settings,
    provider: LLMProvider,
    budget: BudgetBank,
) -> GraphDeps:
    wrapped = BudgetedProvider(
        provider,
        budget,
        request_timeout_s=settings.llm_request_timeout_s,
        max_output_tokens=settings.llm_max_output_tokens,
    )
    return GraphDeps(
        provider=wrapped,
        session=session,
        store=getattr(request.app.state, "vector_store", None),
        reports_path=settings.reports_path,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )


@router.post("/ask", response_model=AskResponse)
async def ask(
    payload: AskRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    budget: Annotated[BudgetBank, Depends(get_budget)],
    provider: Annotated[LLMProvider, Depends(get_provider)],
) -> AskResponse:
    run_id = uuid.uuid4().hex
    token = run_id_var.set(run_id)
    started = time.perf_counter()
    reservation: BudgetReservation | None = None
    try:
        run = Run(run_id=run_id, question=payload.question)
        session.add(run)
        await session.commit()

        try:
            reservation = await reserve_budget(
                session,
                settings,
                estimate_usage(payload.question, settings),
            )
        except BudgetExceeded as error:
            latency_ms = int((time.perf_counter() - started) * 1000)
            answer = f"Budget refused: {error}"
            run.status = "refused"
            run.answer = answer
            run.tokens = 0
            run.cost_est = Decimal("0")
            run.latency_ms = latency_ms
            await session.commit()
            return AskResponse(
                run_id=run_id,
                status="refused",
                answer=answer,
                refusal=RefusalInfo(code="REFUSED", reason=str(error)),
                tokens=0,
                cost_est=Decimal("0"),
                latency_ms=latency_ms,
            )

        deps = _deps(request, session, settings, provider, budget)
        state = AgentState(
            run_id=run_id,
            question=payload.question,
            session_id=payload.session_id,
            action=payload.action,
        )
        try:
            result = await run_agent(deps, request.app.state.checkpointer, state)
        except LLMError:
            result = type(
                "Result",
                (),
                {
                    "state": state.model_copy(
                        update={"status": "failed", "refusal": "the provider failed"}
                    ),
                    "interrupted": False,
                },
            )()

        final = result.state
        approval_id: str | None = None
        status: RunStatus = "awaiting_approval" if result.interrupted else final.status
        if result.interrupted:
            view = await approvals.create_pending(session, run_id, payload.action)
            approval_id = view.approval_id

        latency_ms = int((time.perf_counter() - started) * 1000)
        snapshot = budget.snapshot()
        run.status = status
        run.path_taken = final.path
        run.answer = final.answer
        run.sql_text = final.sql
        run.sources = [item.model_dump() for item in final.evidence]
        run.tokens = snapshot["run_tokens"]
        run.cost_est = snapshot["run_cost_usd"]
        run.latency_ms = latency_ms
        await session.commit()

        logger.info("ask completed", extra={"status": status, "latency_ms": latency_ms})

        return AskResponse(
            run_id=run_id,
            status=status,
            answer=final.answer,
            path=final.path,
            evidence=[Evidence(**item.model_dump()) for item in final.evidence],
            refusal=RefusalInfo(code="REFUSED", reason=final.refusal) if final.refusal else None,
            approval_id=approval_id,
            tokens=snapshot["run_tokens"],
            cost_est=snapshot["run_cost_usd"],
            latency_ms=latency_ms,
        )
    finally:
        if reservation is not None:
            await session.rollback()
            snapshot = budget.snapshot()
            tokens = int(snapshot["run_tokens"])
            cost = Decimal(str(snapshot["run_cost_usd"]))
            if tokens == 0 and cost == 0:
                await release_budget(session, reservation)
            else:
                await settle_budget(session, reservation, tokens, cost)
        run_id_var.reset(token)


@router.post("/approve/{approval_id}", response_model=ApprovalResponse)
async def approve(
    approval_id: str,
    payload: ApprovalRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    budget: Annotated[BudgetBank, Depends(get_budget)],
    provider: Annotated[LLMProvider, Depends(get_provider)],
) -> ApprovalResponse:
    row = await approvals.get(session, approval_id)
    if row is None:
        raise HTTPException(status_code=404, detail="approval not found")
    if row.status != "pending":
        raise HTTPException(status_code=409, detail="approval already decided")

    deps = _deps(request, session, settings, provider, budget)
    try:
        result = await resume_agent(
            deps,
            request.app.state.checkpointer,
            row.run_id,
            payload.approved,
        )
    except Exception as error:
        raise HTTPException(status_code=409, detail="approval expired, ask again") from error

    view = await approvals.decide(session, row, payload.approved)
    run = await session.get(Run, row.run_id)
    if run is not None:
        run.status = result.state.status
        await session.commit()
    return ApprovalResponse(approval_id=view.approval_id, status=view.status)
