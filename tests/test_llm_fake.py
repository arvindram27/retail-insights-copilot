"""Tests for the deterministic fake provider."""

from __future__ import annotations

import time

import pytest
from app.llm.base import FakeScriptMissing, LLMProvider, Message
from app.llm.fake import EMBEDDING_DIMENSIONS, FakeProvider, prompt_key
from pydantic import BaseModel


class Answer(BaseModel):
    ok: bool


def _messages(content: str = "q") -> list[Message]:
    return [Message(role="user", content=content)]


def test_fake_satisfies_protocol() -> None:
    assert isinstance(FakeProvider(), LLMProvider)


async def test_complete_returns_validated_schema() -> None:
    provider = FakeProvider()
    provider.script(prompt_key(_messages()), {"ok": True})

    result = await provider.complete(_messages(), Answer)

    assert isinstance(result.parsed, Answer)
    assert result.parsed.ok is True


async def test_complete_usage_follows_token_rule() -> None:
    provider = FakeProvider()
    provider.script(prompt_key(_messages("abcd")), {"ok": True})

    result = await provider.complete(_messages("abcd"), Answer)

    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 3
    assert result.usage.total_tokens == 4


async def test_complete_is_deterministic() -> None:
    provider = FakeProvider()
    provider.script(prompt_key(_messages()), {"ok": False})

    first = await provider.complete(_messages(), Answer)
    second = await provider.complete(_messages(), Answer)

    assert first.parsed == second.parsed
    assert first.usage == second.usage
    assert first.raw_text == second.raw_text


async def test_unknown_prompt_raises() -> None:
    provider = FakeProvider()

    with pytest.raises(FakeScriptMissing):
        await provider.complete(_messages("missing"), Answer)


async def test_scripted_failure_propagates() -> None:
    provider = FakeProvider()
    provider.fail(prompt_key(_messages()), RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await provider.complete(_messages(), Answer)


async def test_delay_is_awaited() -> None:
    provider = FakeProvider(delay_s=0.05)
    provider.script(prompt_key(_messages()), {"ok": True})

    started = time.monotonic()
    await provider.complete(_messages(), Answer)

    assert time.monotonic() - started >= 0.04


async def test_embed_has_fixed_dimensions() -> None:
    vectors = await FakeProvider().embed(["milk"])

    assert len(vectors) == 1
    assert len(vectors[0]) == EMBEDDING_DIMENSIONS


async def test_embed_is_deterministic() -> None:
    provider = FakeProvider()

    first = await provider.embed(["milk"])
    second = await provider.embed(["milk"])

    assert first == second


async def test_embed_differs_for_different_text() -> None:
    vector_a, vector_b = await FakeProvider().embed(["milk", "bread"])

    assert vector_a != vector_b
