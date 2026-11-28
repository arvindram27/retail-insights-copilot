"""Classifier tests: four paths and the unknown fallback."""

from __future__ import annotations

from decimal import Decimal

from app.agent.classifier import classify
from app.agent.prompts import classify_messages
from app.llm.budget import BudgetBank, BudgetedProvider, BudgetLimits, PriceBook
from app.llm.fake import FakeProvider, prompt_key


def _provider() -> tuple[BudgetedProvider, FakeProvider]:
    fake = FakeProvider()
    bank = BudgetBank(
        BudgetLimits(
            max_tokens_per_run=100000,
            max_cost_usd_per_run=Decimal("1"),
            max_tokens_per_day=1000000,
            max_cost_usd_per_day=Decimal("10"),
        ),
        PriceBook(input_usd_per_1k=Decimal("0.001"), output_usd_per_1k=Decimal("0.002")),
    )
    return BudgetedProvider(fake, bank, max_output_tokens=1024), fake


async def _route(question: str, path: str) -> str:
    provider, fake = _provider()
    fake.script(prompt_key(classify_messages(question)), {"path": path})
    return await classify(provider, question)


async def test_data_path() -> None:
    assert await _route("how many products", "data") == "data"


async def test_docs_path() -> None:
    assert await _route("what does the dictionary say", "docs") == "docs"


async def test_trend_path() -> None:
    assert await _route("show the food trend", "trend") == "trend"


async def test_out_of_scope_path() -> None:
    assert await _route("write a poem", "out_of_scope") == "out_of_scope"


async def test_unknown_path_falls_back() -> None:
    assert await _route("anything", "banana") == "out_of_scope"


async def test_answer_style_reply_falls_back() -> None:
    answer = "The capital of France is Paris."

    assert await _route("What is the capital of France?", answer) == "out_of_scope"
