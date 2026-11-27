"""P4 stub pipeline: proves the wiring, not the agent.

The question is never sent to the provider. A fixed scripted prompt exercises
the budgeted provider, and the answer is fixed text.
"""

from __future__ import annotations

from pydantic import BaseModel

from app.llm.base import Completion, LLMProvider, Message
from app.llm.budget import BudgetedProvider
from app.llm.fake import FakeProvider, prompt_key

STUB_TEXT = "P4 stub answer. The agent arrives at P7."
STUB_SOURCES: list[dict[str, str]] = [{"kind": "stub", "ref": "p4"}]
STUB_MESSAGES: list[Message] = [Message(role="user", content="p4-stub")]


class StubAnswer(BaseModel):
    text: str


def prime_provider(provider: LLMProvider) -> None:
    """Script the fixed stub response when the fake provider is in use."""
    if isinstance(provider, FakeProvider):
        provider.script(prompt_key(STUB_MESSAGES), {"text": STUB_TEXT})


async def run_stub(provider: BudgetedProvider) -> Completion[StubAnswer]:
    return await provider.complete(STUB_MESSAGES, StubAnswer)
