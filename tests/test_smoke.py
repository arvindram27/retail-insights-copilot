"""P0 smoke tests: import, settings defaults, JSON log shape."""

import json
import logging
import re
from pathlib import Path

import pytest
from app.core.config import Settings
from app.core.logging import JsonFormatter, run_id_var

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_app_imports_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building settings with no environment file and no env vars succeeds."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
    settings = Settings(_env_file=None)

    assert settings.app_env == "local"
    assert settings.log_level == "INFO"
    assert settings.llm_provider == "fake"
    assert settings.database_url == ""


def test_env_example_lists_every_setting_and_no_values() -> None:
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assignments = [line.strip() for line in text.splitlines() if re.match(r"^[A-Z0-9_]+=", line)]

    for field_name in Settings.model_fields:
        expected = f"{field_name.upper()}="
        assert any(line.startswith(expected) for line in assignments), field_name

    for line in assignments:
        assert line.endswith("="), f"value present in .env.example: {line}"


def test_log_record_is_json_with_run_id() -> None:
    token = run_id_var.set("run-test-001")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello %s",
            args=("world",),
            exc_info=None,
        )
        payload = json.loads(JsonFormatter().format(record))
    finally:
        run_id_var.reset(token)

    assert payload["level"] == "INFO"
    assert payload["message"] == "hello world"
    assert payload["run_id"] == "run-test-001"
    assert payload["logger"] == "app.test"
