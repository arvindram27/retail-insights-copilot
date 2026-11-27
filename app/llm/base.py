"""Provider interface shared by the fake and Azure implementations.

Shaped against the Azure OpenAI client (endpoint, API version, deployment,
response_format JSON schema), but this module imports no vendor SDK. The exact
call shape is VERIFY AT P8b, where access and deployment names are confirmed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, TypedDict, runtime_checkable

from pydantic import BaseModel


class Message(TypedDict):
    """One chat message, in the shape both providers accept."""

    role: str
    content: str


class Usage(BaseModel):
    """Token counts reported by a provider for one call."""

    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Completion[T: BaseModel](BaseModel):
    """A parsed model response plus the usage that produced it."""

    parsed: T
    usage: Usage
    model: str
    raw_text: str | None = None


class LLMError(Exception):
    """Base error for provider failures."""


class ProviderNotConfigured(LLMError):
    """The selected provider cannot be built from the current settings."""


class FakeScriptMissing(LLMError):
    """The fake provider has no scripted response for this prompt."""


def estimate_tokens(text: str) -> int:
    """Shared estimate: ceil(characters / 4). Used by the budget check."""
    return math.ceil(len(text) / 4)


@runtime_checkable
class LLMProvider(Protocol):
    """Structural interface implemented by every provider."""

    async def complete[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        timeout_s: float | None = None,
    ) -> Completion[T]: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
