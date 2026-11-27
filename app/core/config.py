"""Typed application settings, loaded once and injected where needed.

P0 rule: settings carry names and safe defaults only. No secret value is
stored, logged or returned by this module. The Azure OpenAI key route is
still OPEN, so no API key field exists here yet.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration read from the environment or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: Literal["local", "ci", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Provider is Azure OpenAI by decision. The fake provider stays the default
    # until the P8b live check is separately approved.
    llm_provider: Literal["fake", "azure"] = "fake"
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = ""
    azure_openai_deployment: str = ""
    azure_openai_embedding_deployment: str = ""

    # Postgres URL; empty until the P9 gate. P1-P8 use temporary SQLite databases.
    database_url: str = ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the single Settings instance for this process."""
    return Settings()
