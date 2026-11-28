"""Typed application settings, loaded once and injected where needed.

P0 rule: settings carry names and safe defaults only. No secret value is
stored, logged or returned by this module. The Azure OpenAI key route is
still OPEN, so no API key field exists here yet.
"""

from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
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
    llm_provider: Literal["fake", "azure", "openai"] = "fake"
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = ""
    azure_openai_deployment: str = ""
    azure_openai_embedding_deployment: str = ""
    # Key comes from the environment only; it is never printed or logged.
    azure_openai_api_key: SecretStr | None = None

    # OpenAI direct (Option B), used only when LLM_PROVIDER=openai.
    openai_direct_api_key: SecretStr | None = None
    openai_direct_model: str = ""
    openai_direct_base_url: str = "https://api.openai.com/v1"

    llm_request_timeout_s: float = 30.0
    llm_max_output_tokens: int = 1024

    # Budget caps default to 0 (deny) so nothing can spend without approval.
    budget_max_tokens_per_run: int = 0
    budget_max_cost_usd_per_run: Decimal = Decimal("0")
    budget_max_tokens_per_day: int = 0
    budget_max_cost_usd_per_day: Decimal = Decimal("0")

    # Prices are configuration, not code. VERIFY AT P8b.
    price_input_usd_per_1k: Decimal = Decimal("0")
    price_output_usd_per_1k: Decimal = Decimal("0")

    # Postgres URL; empty until the P9 gate. P1-P8 use temporary SQLite databases.
    database_url: str = ""

    # Documents path: local vector store folder, embedding size and retrieval.
    vector_store_path: str = "local_qdrant"
    vector_size: int = 16
    retrieval_top_k: int = 5
    retrieval_min_score: float = -1.0

    # Approved reports are written under this relative folder (gitignored).
    reports_path: str = "reports"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the single Settings instance for this process."""
    return Settings()
