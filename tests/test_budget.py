"""Budget bank and budgeted-provider tests, fake provider only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from app.llm.base import LLMError, Message, Usage
from app.llm.budget import (
    BudgetBank,
    BudgetedProvider,
    BudgetExceeded,
    BudgetLimits,
    PriceBook,
)
from app.llm.fake import FakeProvider, prompt_key
from pydantic import BaseModel


class Answer(BaseModel):
    ok: bool


def _messages(content: str = "q") -> list[Message]:
    return [Message(role="user", content=content)]


def _limits(**overrides: object) -> BudgetLimits:
    values: dict[str, object] = {
        "max_tokens_per_run": 100000,
        "max_cost_usd_per_run": Decimal("1"),
        "max_tokens_per_day": 1000000,
        "max_cost_usd_per_day": Decimal("10"),
    }
    values.update(overrides)
    return BudgetLimits(**values)


def _prices() -> PriceBook:
    return PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002"))


def _provider(bank: BudgetBank, **kwargs: object) -> tuple[BudgetedProvider, FakeProvider]:
    fake = FakeProvider()
    fake.script(prompt_key(_messages()), {"ok": True})
    return BudgetedProvider(fake, bank, **kwargs), fake


async def test_under_cap_is_allowed() -> None:
    provider, _ = _provider(BudgetBank(_limits(), _prices()))

    result = await provider.complete(_messages(), Answer)

    assert result.parsed.ok is True


async def test_run_token_cap_exceeded() -> None:
    provider, _ = _provider(BudgetBank(_limits(max_tokens_per_run=10), _prices()))

    with pytest.raises(BudgetExceeded) as error:
        await provider.complete(_messages(), Answer)

    assert error.value.scope == "run_tokens"


async def test_run_cost_cap_exceeded() -> None:
    provider, _ = _provider(BudgetBank(_limits(max_cost_usd_per_run=Decimal("0.0001")), _prices()))

    with pytest.raises(BudgetExceeded) as error:
        await provider.complete(_messages(), Answer)

    assert error.value.scope == "run_cost"


async def test_day_token_cap_exceeded() -> None:
    provider, _ = _provider(BudgetBank(_limits(max_tokens_per_day=10), _prices()))

    with pytest.raises(BudgetExceeded) as error:
        await provider.complete(_messages(), Answer)

    assert error.value.scope == "day_tokens"


async def test_day_cost_cap_exceeded() -> None:
    provider, _ = _provider(BudgetBank(_limits(max_cost_usd_per_day=Decimal("0.0001")), _prices()))

    with pytest.raises(BudgetExceeded) as error:
        await provider.complete(_messages(), Answer)

    assert error.value.scope == "day_cost"


def test_day_rollover_resets_counters() -> None:
    now = [datetime(2026, 1, 1, 23, 0, tzinfo=UTC)]
    bank = BudgetBank(_limits(), _prices(), clock=lambda: now[0])
    bank.record(Usage(input_tokens=100, output_tokens=100))

    assert bank.snapshot()["day_tokens"] == 200

    now[0] = now[0] + timedelta(hours=2)

    assert bank.snapshot()["day_tokens"] == 0
    assert bank.snapshot()["run_tokens"] == 200


async def test_usage_is_recorded() -> None:
    bank = BudgetBank(_limits(), _prices())
    provider, _ = _provider(bank)

    await provider.complete(_messages(), Answer)

    snapshot = bank.snapshot()
    assert snapshot["run_tokens"] > 0
    assert snapshot["run_tokens"] == snapshot["day_tokens"]


def test_cost_arithmetic_is_exact() -> None:
    bank = BudgetBank(_limits(), _prices())

    cost = bank.record(Usage(input_tokens=1000, output_tokens=1000))

    assert cost == Decimal("0.003000")


async def test_cap_blocks_provider_call() -> None:
    provider, fake = _provider(BudgetBank(_limits(max_tokens_per_run=0), _prices()))

    with pytest.raises(BudgetExceeded):
        await provider.complete(_messages(), Answer)

    assert fake.calls == 0


async def test_zero_cap_denies_every_call() -> None:
    provider, _ = _provider(BudgetBank(BudgetLimits(), PriceBook()))

    with pytest.raises(BudgetExceeded):
        await provider.complete(_messages(), Answer)


def test_exceeded_message_names_scope_limit_and_used() -> None:
    bank = BudgetBank(_limits(max_tokens_per_run=10), _prices())

    with pytest.raises(BudgetExceeded) as error:
        bank.check(Usage(input_tokens=5, output_tokens=10))

    message = str(error.value)
    assert "run_tokens" in message
    assert "limit 10" in message
    assert "used 0" in message


async def test_timeout_raises_and_is_not_charged() -> None:
    bank = BudgetBank(_limits(), _prices())
    fake = FakeProvider(delay_s=0.2)
    fake.script(prompt_key(_messages()), {"ok": True})
    provider = BudgetedProvider(fake, bank, request_timeout_s=0.01)

    with pytest.raises(LLMError, match="timed out"):
        await provider.complete(_messages(), Answer)

    assert bank.snapshot()["run_tokens"] == 0
    assert bank.snapshot()["day_tokens"] == 0
