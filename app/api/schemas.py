"""Request and response models for the local API."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

RunStatus = Literal["answered", "refused", "awaiting_approval", "failed"]


class HealthResponse(BaseModel):
    status: str
    app_env: str
    provider: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    action: Literal["none", "save_report"] = "none"


class Evidence(BaseModel):
    kind: str
    ref: str


class RefusalInfo(BaseModel):
    code: str
    reason: str


class AskResponse(BaseModel):
    run_id: str
    status: RunStatus
    answer: str | None = None
    path: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    refusal: RefusalInfo | None = None
    approval_id: str | None = None
    tokens: int = 0
    cost_est: Decimal = Decimal("0")
    latency_ms: int = 0


class ApprovalRequest(BaseModel):
    approved: bool


class ApprovalResponse(BaseModel):
    approval_id: str
    status: str


class RunSummary(BaseModel):
    run_id: str
    question: str
    path_taken: str | None = None
    status: str | None = None
    tokens: int | None = None
    cost_est: Decimal | None = None
    latency_ms: int | None = None
    created_at: datetime


class RunDetail(RunSummary):
    sql_text: str | None = None
    sources: list[Evidence] = Field(default_factory=list)
    answer: str | None = None


class RunList(BaseModel):
    items: list[RunSummary]
    total: int
    limit: int
    offset: int


class ErrorBody(BaseModel):
    code: str
    message: str
    run_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
