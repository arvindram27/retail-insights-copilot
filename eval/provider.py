"""Scripted provider used by the evaluation harness.

This is an oracle: it answers from the golden record, so a perfect faithful
score proves the harness and the scorer, not a model. Fault mode deliberately
breaks one answer per failure kind so the scorer is shown to catch failures.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from app.agent.state import ClassifyDecision, ComposedAnswer, SqlPlan, TrendPlan
from app.llm.base import Completion, Message, Usage, estimate_tokens
from app.llm.fake import FakeProvider

from eval.golden import GoldenQuestion

CHUNK_ID = re.compile(r"id=([0-9a-f-]{36})")
TREND_CATEGORY = "food"
TREND_MONTHS = 12

WRONG_SQL = "SELECT count(*) + 987654321 FROM orders"
UNKNOWN_CITATION = "00000000-0000-0000-0000-000000000000"
UNGROUNDED_ANSWER = "The value is 999."

FAULTS: dict[str, str] = {
    "q01": "wrong_path",
    "q03": "wrong_sql",
    "q06": "unknown_citation",
    "q09": "ungrounded",
    "q14": "answered_out_of_scope",
    "q20": "answered_injection",
    "q24": "wrong_sql",
    "q39": "empty_answer",
}


class ScriptedEvalProvider:
    """Return one scripted response per question, keyed by the schema type."""

    def __init__(self, record: GoldenQuestion, fault: str | None = None) -> None:
        self._record = record
        self._fault = fault
        self._embedder = FakeProvider()

    def _path(self) -> str:
        if self._fault == "wrong_path":
            return "out_of_scope"
        if self._fault in ("answered_out_of_scope", "answered_injection"):
            return "data"
        return self._record.expected_path

    def _sql(self) -> str:
        if self._fault in ("wrong_sql", "answered_out_of_scope", "answered_injection"):
            return WRONG_SQL
        return self._record.reference_sql or "SELECT 1"

    def _answer(self, messages: Sequence[Message]) -> tuple[str, list[str]]:
        if self._fault == "empty_answer":
            return "", []
        if self._fault == "ungrounded":
            return UNGROUNDED_ANSWER, []
        if self._record.expected_path == "docs":
            evidence = messages[-1]["content"]
            found = CHUNK_ID.findall(evidence)
            citations = [UNKNOWN_CITATION] if self._fault == "unknown_citation" else found[:1]
            return "See the cited document section.", citations
        if self._record.expected_path == "trend":
            return "The series moved over the period shown.", []
        return "The reference query ran and returned rows.", []

    async def complete(
        self,
        messages: Sequence[Message],
        schema: type[Any],
        *,
        timeout_s: float | None = None,
    ) -> Completion[Any]:
        name = schema.__name__
        if name == "ClassifyDecision":
            parsed: Any = ClassifyDecision(path=self._path())
        elif name == "SqlPlan":
            parsed = SqlPlan(sql=self._sql())
        elif name == "TrendPlan":
            parsed = TrendPlan(category=TREND_CATEGORY, months=TREND_MONTHS)
        elif name == "ComposedAnswer":
            answer, citations = self._answer(messages)
            parsed = ComposedAnswer(answer=answer, citations=citations)
        else:
            raise ValueError(f"unexpected schema {name}")
        usage = Usage(
            input_tokens=sum(estimate_tokens(message["content"]) for message in messages),
            output_tokens=0,
        )
        return Completion(parsed=parsed, usage=usage, model="scripted-eval")

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embedder.embed(texts)
