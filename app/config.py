from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per 1M tokens (input, output). Update when provider prices change.
MODEL_PRICES_USD_PER_MTOK: dict[str, tuple[Decimal, Decimal]] = {
    "claude-opus-5-5": (Decimal("4.00"), Decimal("20.00")),
    "claude-sonnet-5-5": (Decimal("2.00"), Decimal("10.00")),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
    "fake-model": (Decimal("0"), Decimal("0")),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://are:are@localhost:5433/are"
    api_keys: SecretStr = SecretStr("dev-key:dev-user")

    llm_provider: Literal["fake", "anthropic"] = "fake"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_output_tokens: int = 8000
    llm_validation_retries: int = 2

    # Search (D2: Tavily behind SearchAdapter; "fake" needs no key and no network)
    search_provider: Literal["fake", "tavily"] = "fake"
    tavily_api_key: SecretStr | None = None
    search_max_results: int = Field(default=5, ge=1, le=10)

    # safe_fetch limits (SEC-04) and retry policy (OR-03)
    fetch_max_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    fetch_timeout_seconds: float = Field(default=20.0, gt=0)
    fetch_max_redirects: int = Field(default=3, ge=0, le=10)
    tool_max_retries: int = Field(default=2, ge=0, le=5)
    tool_retry_base_seconds: float = Field(default=0.5, ge=0)
    tool_retry_max_seconds: float = Field(default=10.0, ge=0)

    # Researcher (per sub-task)
    research_sources_per_task: int = Field(default=3, ge=1, le=10)
    research_passages_per_source: int = Field(default=4, ge=1, le=20)
    research_passage_chars: int = Field(default=1200, ge=200, le=2000)

    # Verification and writing (Sprint 3). Output caps are also what the LLM budget reserves.
    claims_max_output_tokens: int = Field(default=1500, ge=200, le=8000)
    verifier_max_output_tokens: int = Field(default=1500, ge=200, le=8000)
    writer_max_output_tokens: int = Field(default=3000, ge=500, le=16000)
    analysis_passages_per_task: int = Field(default=8, ge=1, le=30)
    analysis_max_claims_per_task: int = Field(default=6, ge=1, le=20)

    # Text extraction of fetched documents (SEC-04): separate worker processes with a hard
    # wall-clock timeout; on POSIX also an address-space limit per worker.
    extract_isolation: bool = True
    extract_timeout_seconds: float = Field(default=15.0, gt=0, le=300)
    extract_max_memory_mb: int = Field(default=512, ge=128)
    extract_workers: int = Field(default=2, ge=1, le=8)

    worker_lease_seconds: int = 30
    worker_poll_seconds: float = 1.0
    worker_max_claims: int = Field(default=3, ge=1)

    log_level: str = "INFO"

    @field_validator("database_url")
    @classmethod
    def _require_async_driver(cls, v: str) -> str:
        if v.startswith("postgresql://"):
            return v.replace("postgresql://", "postgresql+asyncpg://", 1)
        return v

    def api_key_owners(self) -> dict[str, str]:
        """Parse `API_KEYS` ("key:owner,key2:owner2") into {key: owner_id}."""
        pairs: dict[str, str] = {}
        for item in self.api_keys.get_secret_value().split(","):
            item = item.strip()
            if not item:
                continue
            key, sep, owner = item.partition(":")
            if not sep or not key or not owner:
                raise ValueError("API_KEYS entries must look like key:owner")
            pairs[key] = owner
        return pairs


@lru_cache
def get_settings() -> Settings:
    return Settings()
