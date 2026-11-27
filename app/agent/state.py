"""State and shared models for the agent graph."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

PathName = Literal["data", "docs", "trend", "out_of_scope"]
RunStatus = Literal["answered", "refused", "awaiting_approval", "failed"]
ActionName = Literal["none", "save_report"]


class Evidence(BaseModel):
    kind: str
    ref: str


class TrendPoint(BaseModel):
    series_code: str
    period: date
    value_usd_millions: Decimal | None = None
    seasonally_adj: bool = False
    error_data: str | None = None


class TrendSummary(BaseModel):
    first: Decimal | None = None
    last: Decimal | None = None
    absolute_change: Decimal | None = None
    percent_change: Decimal | None = None
    points: int = 0


class TrendResult(BaseModel):
    category: str
    points: list[TrendPoint] = Field(default_factory=list)
    refused: bool = False
    reason: str | None = None


class ClassifyDecision(BaseModel):
    path: str = "out_of_scope"


class SqlPlan(BaseModel):
    sql: str = ""


class TrendPlan(BaseModel):
    category: str = ""
    months: int = 12


class ComposedAnswer(BaseModel):
    answer: str = ""
    citations: list[str] = Field(default_factory=list)


class AgentState(BaseModel):
    run_id: str
    question: str
    session_id: str | None = None
    action: ActionName = "none"
    path: PathName | None = None
    sql: str | None = None
    sql_error: str | None = None
    rows: list[list[str]] = Field(default_factory=list)
    row_count: int = 0
    chunks: list[dict[str, str]] = Field(default_factory=list)
    series: list[TrendPoint] = Field(default_factory=list)
    summary: TrendSummary | None = None
    answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    refusal: str | None = None
    status: RunStatus = "failed"
    attempts: int = 0
    approval_decision: str | None = None
    report_path: str | None = None


class AgentRun(BaseModel):
    state: AgentState
    interrupted: bool = False
