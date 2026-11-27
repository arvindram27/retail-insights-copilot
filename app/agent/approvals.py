"""Approval records and decisions."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Approval

ApprovalStatus = Literal["pending", "approved", "rejected"]


class ApprovalView(BaseModel):
    approval_id: str
    run_id: str
    action: str | None
    status: str


async def create_pending(
    session: AsyncSession,
    run_id: str,
    action: str,
    payload: dict[str, object] | None = None,
) -> ApprovalView:
    row = Approval(
        approval_id=uuid.uuid4().hex,
        run_id=run_id,
        action=action,
        payload=payload or {"action": action},
        status="pending",
    )
    session.add(row)
    await session.commit()
    return ApprovalView(
        approval_id=row.approval_id,
        run_id=row.run_id,
        action=row.action,
        status=row.status,
    )


async def get(session: AsyncSession, approval_id: str) -> Approval | None:
    return await session.get(Approval, approval_id)


async def decide(session: AsyncSession, row: Approval, approved: bool) -> ApprovalView:
    row.status = "approved" if approved else "rejected"
    await session.commit()
    return ApprovalView(
        approval_id=row.approval_id,
        run_id=row.run_id,
        action=row.action,
        status=row.status,
    )
