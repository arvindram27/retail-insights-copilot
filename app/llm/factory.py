"""Build the configured provider. No vendor SDK is imported."""

from __future__ import annotations

from app.core.config import Settings
from app.llm.base import LLMProvider, ProviderNotConfigured
from app.llm.fake import FakeProvider


def build_provider(settings: Settings) -> LLMProvider:
    """Return the provider named by settings; Azure arrives at P8b."""
    if settings.llm_provider == "fake":
        return FakeProvider()
    raise ProviderNotConfigured("Azure OpenAI is not implemented until P8b; access is unconfirmed.")
