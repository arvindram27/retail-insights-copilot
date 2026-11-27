"""Deterministic fake provider for tests. No vendor SDK is imported."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.llm.base import (
    Completion,
    FakeScriptMissing,
    Message,
    Usage,
    estimate_tokens,
)

EMBEDDING_DIMENSIONS = 16


def prompt_key(messages: Sequence[Message]) -> str:
    """Stable key for a message list, used to look up a scripted response."""
    return "\n".join(f"{message['role']}:{message['content']}" for message in messages)


def _embedding(text: str) -> list[float]:
    """Deterministic pseudo-embedding: 16 values derived from the text hash."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values: list[float] = []
    for index in range(EMBEDDING_DIMENSIONS):
        byte = digest[index % len(digest)]
        values.append(round((byte / 255.0) * 2.0 - 1.0, 6))
    return values


@dataclass
class FakeProvider:
    """Scripted, deterministic provider used by every P3 test."""

    responses: dict[str, object] = field(default_factory=dict)
    failures: dict[str, Exception] = field(default_factory=dict)
    delay_s: float = 0.0
    model: str = "fake-model"
    calls: int = 0

    def script(self, key: str, payload: object) -> None:
        """Register the response returned for a prompt key."""
        self.responses[key] = payload

    def fail(self, key: str, error: Exception) -> None:
        """Register an exception raised for a prompt key."""
        self.failures[key] = error

    async def complete(
        self,
        messages: Sequence[Message],
        schema,
        *,
        timeout_s: float | None = None,
    ) -> Completion:
        self.calls += 1
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        key = prompt_key(messages)
        if key in self.failures:
            raise self.failures[key]
        if key not in self.responses:
            raise FakeScriptMissing(key)
        payload = self.responses[key]
        parsed = schema.model_validate(payload)
        raw_text = json.dumps(payload, sort_keys=True)
        usage = Usage(
            input_tokens=sum(estimate_tokens(m["content"]) for m in messages),
            output_tokens=estimate_tokens(raw_text),
        )
        return Completion(parsed=parsed, usage=usage, model=self.model, raw_text=raw_text)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_embedding(text) for text in texts]
