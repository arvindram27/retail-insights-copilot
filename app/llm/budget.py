"""Budget bank: per-run and per-day caps on tokens and USD spend.

Prices are configuration, never hard-coded. The day key is the UTC date, the
same clock as runs.created_at (brief change C4). The day ledger lives in
process memory at P3; that gap is documented and closed at P4/P9.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from app.llm.base import (
    Completion,
    LLMError,
    LLMProvider,
    Message,
    Usage,
    estimate_tokens,
)

MICRO = Decimal("0.000001")
TOKEN_SAFETY_FACTOR = 2


def budget_tokens(text: str) -> int:
    """Conservative input estimate: real tokens run above the char/4 estimate."""
    return estimate_tokens(text) * TOKEN_SAFETY_FACTOR


def _utcnow() -> datetime:
    return datetime.now(UTC)


class BudgetLimits(BaseModel):
    """Caps for one run and for one UTC day. Zero means deny."""

    max_tokens_per_run: int = 0
    max_cost_usd_per_run: Decimal = Decimal("0")
    max_tokens_per_day: int = 0
    max_cost_usd_per_day: Decimal = Decimal("0")


class PriceBook(BaseModel):
    """Prices are configuration values, not code. VERIFY AT P8b."""

    input_usd_per_1k: Decimal = Decimal("0")
    output_usd_per_1k: Decimal = Decimal("0")


class BudgetExceeded(LLMError):
    """Raised before a call that would cross a cap."""

    def __init__(self, scope: str, limit: Any, used: Any) -> None:
        self.scope = scope
        self.limit = limit
        self.used = used
        super().__init__(f"budget exceeded ({scope}): limit {limit}, used {used}")


class BudgetBank:
    """Tracks run and day totals and refuses calls that would cross a cap."""

    def __init__(
        self,
        limits: BudgetLimits,
        prices: PriceBook,
        *,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._limits = limits
        self._prices = prices
        self._clock = clock
        self._day = clock().date()
        self._run_tokens = 0
        self._run_cost = Decimal("0")
        self._day_tokens = 0
        self._day_cost = Decimal("0")

    def _roll_day(self) -> None:
        today = self._clock().date()
        if today != self._day:
            self._day = today
            self._day_tokens = 0
            self._day_cost = Decimal("0")

    def _cost(self, usage: Usage) -> Decimal:
        cost = (
            Decimal(usage.input_tokens) / Decimal(1000) * self._prices.input_usd_per_1k
            + Decimal(usage.output_tokens) / Decimal(1000) * self._prices.output_usd_per_1k
        )
        return cost.quantize(MICRO)

    def check(self, estimated: Usage) -> None:
        """Refuse the call if the estimate would cross any cap."""
        self._roll_day()
        tokens = estimated.total_tokens
        cost = self._cost(estimated)
        if self._run_tokens + tokens > self._limits.max_tokens_per_run:
            raise BudgetExceeded("run_tokens", self._limits.max_tokens_per_run, self._run_tokens)
        if self._run_cost + cost > self._limits.max_cost_usd_per_run:
            raise BudgetExceeded("run_cost", self._limits.max_cost_usd_per_run, self._run_cost)
        if self._day_tokens + tokens > self._limits.max_tokens_per_day:
            raise BudgetExceeded("day_tokens", self._limits.max_tokens_per_day, self._day_tokens)
        if self._day_cost + cost > self._limits.max_cost_usd_per_day:
            raise BudgetExceeded("day_cost", self._limits.max_cost_usd_per_day, self._day_cost)

    def record(self, usage: Usage) -> Decimal:
        """Add real usage after a call and return its cost."""
        self._roll_day()
        cost = self._cost(usage)
        self._run_tokens += usage.total_tokens
        self._run_cost += cost
        self._day_tokens += usage.total_tokens
        self._day_cost += cost
        return cost

    def new_run(self) -> None:
        """Reset the per-run counters; day totals carry over."""
        self._run_tokens = 0
        self._run_cost = Decimal("0")

    def seed_day(self, tokens: int, cost: Decimal) -> None:
        """Seed day totals from the database and pin the day key to today.

        Also setting the key stops the next check from treating the day as
        changed and resetting the totals to zero (fix C2).
        """
        self._day = self._clock().date()
        self._day_tokens = tokens
        self._day_cost = cost

    def snapshot(self) -> dict[str, Any]:
        self._roll_day()
        return {
            "run_tokens": self._run_tokens,
            "run_cost_usd": self._run_cost,
            "day_tokens": self._day_tokens,
            "day_cost_usd": self._day_cost,
            "day": self._day.isoformat(),
        }


class BudgetedProvider:
    """Wraps a provider: check the estimate, call, then record real usage."""

    def __init__(
        self,
        provider: LLMProvider,
        bank: BudgetBank,
        *,
        request_timeout_s: float = 30.0,
        max_output_tokens: int = 1024,
    ) -> None:
        self._provider = provider
        self._bank = bank
        self._timeout_s = request_timeout_s
        self._max_output_tokens = max_output_tokens

    async def complete(
        self,
        messages: Sequence[Message],
        schema,
        *,
        timeout_s: float | None = None,
    ) -> Completion:
        estimated = Usage(
            input_tokens=sum(budget_tokens(m["content"]) for m in messages),
            output_tokens=self._max_output_tokens,
        )
        self._bank.check(estimated)
        try:
            result = await asyncio.wait_for(
                self._provider.complete(messages, schema),
                timeout=self._timeout_s,
            )
        except TimeoutError as exc:
            raise LLMError(f"provider timed out after {self._timeout_s}s") from exc
        self._bank.record(result.usage)
        return result

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        estimated = Usage(
            input_tokens=sum(budget_tokens(text) for text in texts),
            output_tokens=0,
        )
        self._bank.check(estimated)
        vectors = await self._provider.embed(texts)
        # The fake provider reports no usage, so the estimate is what is recorded.
        self._bank.record(estimated)
        return vectors
