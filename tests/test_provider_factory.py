"""Provider factory tests, including the no-vendor-import guard."""

from __future__ import annotations

import sys
from decimal import Decimal

import pytest
from app.core.config import Settings
from app.llm.base import ProviderNotConfigured
from app.llm.factory import build_provider
from app.llm.fake import FakeProvider
from pydantic import SecretStr


def test_factory_returns_fake_provider() -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "fake"
    assert isinstance(build_provider(settings), FakeProvider)


def test_factory_builds_openai_direct_with_key_and_model() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_direct_api_key=SecretStr("sentinel-key"),
        openai_direct_model="sentinel-model",
        price_input_usd_per_1k=Decimal("0.001"),
        price_output_usd_per_1k=Decimal("0.002"),
    )

    from app.llm.openai_direct import OpenAIDirectProvider

    assert isinstance(build_provider(settings), OpenAIDirectProvider)


def test_factory_openai_zero_input_price_fails_closed() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_direct_api_key=SecretStr("sentinel-key"),
        openai_direct_model="sentinel-model",
        price_input_usd_per_1k=Decimal("0"),
        price_output_usd_per_1k=Decimal("0.002"),
    )

    with pytest.raises(ProviderNotConfigured) as error:
        build_provider(settings)

    assert "PRICE_INPUT_USD_PER_1K" in str(error.value)
    assert "sentinel-model" not in str(error.value)


def test_factory_openai_zero_output_price_fails_closed() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_direct_api_key=SecretStr("sentinel-key"),
        openai_direct_model="sentinel-model",
        price_input_usd_per_1k=Decimal("0.001"),
        price_output_usd_per_1k=Decimal("0"),
    )

    with pytest.raises(ProviderNotConfigured) as error:
        build_provider(settings)

    assert "PRICE_OUTPUT_USD_PER_1K" in str(error.value)
    assert "sentinel-model" not in str(error.value)


def test_factory_openai_without_key_raises_without_values() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_direct_api_key=SecretStr(""),
        openai_direct_model="sentinel-model",
    )

    with pytest.raises(ProviderNotConfigured) as error:
        build_provider(settings)

    assert "sentinel-model" not in str(error.value)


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
