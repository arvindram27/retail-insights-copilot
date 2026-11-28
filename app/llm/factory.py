"""Build the configured provider. No vendor SDK is imported."""

from __future__ import annotations

from app.core.config import Settings
from app.llm.base import LLMProvider, ProviderNotConfigured
from app.llm.fake import FakeProvider


def build_provider(settings: Settings) -> LLMProvider:
    """Return the provider named by settings; Azure arrives at P8b."""
    if settings.llm_provider == "fake":
        return FakeProvider()
    if settings.llm_provider == "openai":
        from app.llm.openai_direct import OpenAIDirectProvider

        key = settings.openai_direct_api_key
        missing = key is None or not key.get_secret_value() or not settings.openai_direct_model
        if missing:
            raise ProviderNotConfigured(
                "OPENAI_DIRECT_API_KEY and OPENAI_DIRECT_MODEL are required"
            )
        if settings.price_input_usd_per_1k <= 0 or settings.price_output_usd_per_1k <= 0:
            raise ProviderNotConfigured(
                "PRICE_INPUT_USD_PER_1K and PRICE_OUTPUT_USD_PER_1K must be positive"
            )
        return OpenAIDirectProvider(settings)
    raise ProviderNotConfigured("Azure OpenAI is not implemented until P8b; access is unconfirmed.")
