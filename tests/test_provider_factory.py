"""Provider factory tests, including the no-vendor-import guard."""

from __future__ import annotations

import sys

import pytest
from app.core.config import Settings
from app.llm.base import ProviderNotConfigured
from app.llm.factory import build_provider
from app.llm.fake import FakeProvider


def test_factory_returns_fake_provider() -> None:
    settings = Settings(_env_file=None)

    assert isinstance(build_provider(settings), FakeProvider)


def test_factory_azure_raises_provider_not_configured() -> None:
    settings = Settings(_env_file=None, llm_provider="azure")

    with pytest.raises(ProviderNotConfigured):
        build_provider(settings)


def test_no_openai_import_for_fake_provider() -> None:
    build_provider(Settings(_env_file=None))

    assert "openai" not in sys.modules


def test_openai_api_key_is_never_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sentinel-not-a-key")

    settings = Settings(_env_file=None)

    assert settings.azure_openai_api_key is None
    assert "sentinel-not-a-key" not in repr(settings)
