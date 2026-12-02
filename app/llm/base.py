"""Provider-neutral LLM contract. Agents depend on this, never on a vendor SDK."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel

from app.config import MODEL_PRICES_USD_PER_MTOK
from app.schemas.common import Usage


@dataclass(frozen=True)
class LLMResult[T: BaseModel]:
    output: T
    usage: Usage
    model: str
    provider: str
    duration_ms: int
    request_id: str | None = None


@dataclass
class LLMError(Exception):
    code: str
    message: str
    retryable: bool = False
    usage: Usage = field(default_factory=Usage)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class LLMTransientError(LLMError):
    """Timeout / 429 / 5xx after the SDK's own bounded retries (OR-03)."""


class LLMPermanentError(LLMError):
    """Non-retryable provider error (persistent 4xx, auth, bad request)."""


class LLMRefusal(LLMError):
    """The model declined the request."""


class LLMOutputInvalid(LLMError):
    """Output did not match the requested schema; the caller may retry with feedback."""


class LLMAdapter(Protocol):
    provider: str
    model: str

    async def generate_structured[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output_type: type[T],
        purpose: str,
        max_tokens: int | None = None,
    ) -> LLMResult[T]:
        """Return `output_type` parsed from the model, or raise an `LLMError` subclass.

        `purpose` names the calling agent (e.g. "planner"); it is used for logging and by the
        fake provider to pick scripted responses.
        """
        ...


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    prices = MODEL_PRICES_USD_PER_MTOK.get(model)
    if prices is None:
        return Decimal("0")
    in_price, out_price = prices
    return (in_price * input_tokens + out_price * output_tokens) / Decimal(1_000_000)
