"""Route a question to one of the four paths, through the budgeted provider."""

from __future__ import annotations

from app.agent.prompts import classify_messages
from app.agent.state import ClassifyDecision
from app.llm.budget import BudgetedProvider

PATHS = ("data", "docs", "trend", "out_of_scope")


async def classify(provider: BudgetedProvider, question: str) -> str:
    completion = await provider.complete(classify_messages(question), ClassifyDecision)
    path = completion.parsed.path.strip().lower()
    return path if path in PATHS else "out_of_scope"
