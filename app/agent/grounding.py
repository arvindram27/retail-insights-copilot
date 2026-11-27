"""Grounding: every number in an answer must appear in the evidence.

A number is grounded only if an equal Decimal appears in the evidence. Numbers
that appear only in the question are not evidence.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[Decimal]:
    values: list[Decimal] = []
    for match in NUMBER.findall(text):
        try:
            values.append(Decimal(match.replace(",", "")))
        except InvalidOperation:
            continue
    return values


def ungrounded(answer: str, evidence: str) -> list[str]:
    allowed = set(numbers_in(evidence))
    return [str(value) for value in numbers_in(answer) if value not in allowed]
