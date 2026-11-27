"""GET /runs and GET /runs/{run_id}."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_session
from app.api.schemas import Evidence, RunDetail, RunList, RunStatus, RunSummary
from app.db.models import Run

router = APIRouter()


def _summary(run: Run) -> RunSummary:
    return RunSummary(
        run_id=run.run_id,
        question=run.question,
        path_taken=run.path_taken,
        status=run.status,
        tokens=run.tokens,
        cost_est=run.cost_est,
        latency_ms=run.latency_ms,
        created_at=run.created_at,
    )


def _evidence(run: Run) -> list[Evidence]:
    return [
        Evidence(kind=str(item.get("kind", "")), ref=str(item.get("ref", "")))
        for item in (run.sources or [])
    ]


@router.get("/runs", response_model=RunList)
async def list_runs(
    session: Annotated[AsyncSession, Depends(get_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[RunStatus | None, Query()] = None,
) -> RunList:
    filters = []
    if status is not None:
        filters.append(Run.status == status)

    stmt = select(Run).where(*filters).order_by(Run.created_at.desc()).limit(limit).offset(offset)
    count_stmt = select(func.count()).select_from(Run).where(*filters)

    rows = (await session.execute(stmt)).scalars().all()
    total = (await session.execute(count_stmt)).scalar_one()

    return RunList(
        items=[_summary(run) for run in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/runs/{run_id}", response_model=RunDetail)
async def get_run(
    run_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> RunDetail:
    run = await session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")

    return RunDetail(
        **_summary(run).model_dump(),
        sql_text=run.sql_text,
        sources=_evidence(run),
        answer=run.answer,
    )
