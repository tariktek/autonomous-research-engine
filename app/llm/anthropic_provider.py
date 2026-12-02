"""Claude provider via the official Anthropic SDK (structured outputs with Pydantic)."""

import logging
import time
from typing import cast

import anthropic
from anthropic import omit
from anthropic.types.beta import BetaOutputConfigParam
from pydantic import BaseModel, ValidationError

from app.llm.base import (
    LLMOutputInvalid,
    LLMPermanentError,
    LLMRefusal,
    LLMResult,
    LLMTransientError,
    estimate_cost,
)
from app.schemas.common import Usage

log = logging.getLogger(__name__)

# Server-side refusal fallback: on a policy decline the API re-runs the request on a fallback
# model inside the same call. Pass use_fallbacks=False to disable.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    provider = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        effort: str,
        max_output_tokens: int,
        client: anthropic.AsyncAnthropic | None = None,
        use_fallbacks: bool = True,
    ) -> None:
        self.model = model
        self._effort = effort
        self._max_output_tokens = max_output_tokens
        self._use_fallbacks = use_fallbacks
        # The SDK retries 408/409/429/5xx and connection errors with backoff and honours
        # Retry-After; max_retries=2 matches OR-03.
        self._client = client or anthropic.AsyncAnthropic(max_retries=2, timeout=120.0)

    async def generate_structured[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output_type: type[T],
        purpose: str,
        max_tokens: int | None = None,
    ) -> LLMResult[T]:
        started = time.monotonic()
        try:
            response = await self._client.beta.messages.parse(
                model=self.model,
                max_tokens=max_tokens or self._max_output_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=output_type,
                output_config=cast(BetaOutputConfigParam, {"effort": self._effort}),
                betas=[FALLBACK_BETA] if self._use_fallbacks else omit,
                fallbacks="default" if self._use_fallbacks else omit,
            )
        except ValidationError as exc:
            raise LLMOutputInvalid("schema_mismatch", _short(exc)) from exc
        except (anthropic.RateLimitError, anthropic.InternalServerError) as exc:
            raise LLMTransientError(
                f"provider_{exc.status_code}", "provider overloaded", retryable=True
            ) from exc
        except (anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
            raise LLMTransientError(
                "provider_unreachable", type(exc).__name__, retryable=True
            ) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500:
                raise LLMTransientError(
                    f"provider_{exc.status_code}", "provider error", retryable=True
                ) from exc
            raise LLMPermanentError(f"provider_{exc.status_code}", exc.message) from exc

        duration_ms = int((time.monotonic() - started) * 1000)
        served_model = response.model or self.model
        in_tok = response.usage.input_tokens + (response.usage.cache_read_input_tokens or 0)
        out_tok = response.usage.output_tokens
        usage = Usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            llm_calls=1,
            cost_usd=estimate_cost(served_model, in_tok, out_tok),
        )
        log.info(
            "llm call",
            extra={
                "provider": self.provider,
                "model": served_model,
                "node": purpose,
                "duration_ms": duration_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "request_id": response._request_id,
            },
        )

        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            raise LLMRefusal("refusal", f"model declined (category={category})", usage=usage)
        if response.stop_reason == "max_tokens":
            raise LLMOutputInvalid("truncated", "output hit max_tokens", usage=usage)
        parsed = response.parsed_output
        if parsed is None:
            raise LLMOutputInvalid("no_parsed_output", "no structured output", usage=usage)

        return LLMResult(
            output=parsed,
            usage=usage,
            model=served_model,
            provider=self.provider,
            duration_ms=duration_ms,
            request_id=response._request_id,
        )


def _short(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
