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
