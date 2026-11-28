"""Live-check CLI tests: offline dry run, call cap and fake-provider refusal."""

from __future__ import annotations

from app.core.config import Settings
from eval.live_check import main
from pydantic import SecretStr


def test_dry_run_is_offline_and_counts_calls(capsys) -> None:
    code = main(
        ["--dry-run"],
        settings=Settings(_env_file=None, llm_provider="fake"),
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "mode=dry-run" in output
    assert "plumbing check only" in output
    assert "total_calls=10" in output
    assert "ledger_before" in output
    assert "ledger_after" in output


def test_call_limit_stops_the_run(capsys) -> None:
    code = main(
        ["--dry-run", "--max-calls", "2"],
        settings=Settings(_env_file=None, llm_provider="fake"),
    )

    output = capsys.readouterr().out
    assert code == 1
    assert "call limit" in output


def test_live_refuses_fake_provider_without_leaking_key(capsys) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        openai_direct_api_key=SecretStr("sentinel-key"),
    )

    code = main(["--live"], settings=settings)

    output = capsys.readouterr().out
    assert code == 1
    assert "refused" in output
    assert "sentinel-key" not in output
