"""Grounding tests: number normalisation and evidence checks."""

from __future__ import annotations

from decimal import Decimal

from app.agent.grounding import numbers_in, ungrounded


def test_thousands_separator_matches() -> None:
    assert ungrounded("1,234.50", "1234.5") == []


def test_trailing_zeros_match() -> None:
    assert ungrounded("1234.5", "1234.50") == []


def test_rounded_value_does_not_match() -> None:
    assert ungrounded("3.14", "3.14159") == ["3.14"]


def test_number_only_in_question_is_not_evidence() -> None:
    assert ungrounded("42", "no numbers here") == ["42"]


def test_answer_without_numbers_passes() -> None:
    assert ungrounded("no digits at all", "") == []


def test_negative_numbers_match() -> None:
    assert ungrounded("-5.5", "-5.5") == []
    assert numbers_in("-5.5")[0] == Decimal("-5.5")
