"""Bounded retry for tool calls (OR-03).

Only timeouts, HTTP 429 and HTTP 5xx are retried, at most `max_retries` extra attempts, with
full-jitter exponential backoff or the server's `Retry-After` (capped). Persistent 4xx and every
other error propagate unchanged on the first attempt. When the retries are used up the last
failure becomes a `ToolTransient`.
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING
from uuid import UUID

import httpx

from app.tools.ports import ToolTransient

if TYPE_CHECKING:
    from app.config import Settings

log = logging.getLogger(__name__)


class RetryableHTTP(Exception):
    """Raised by a tool op for a 429 / 5xx response; `with_retry` decides whether to try again."""

    def __init__(self, status: int, retry_after: float | None = None) -> None:
        super().__init__(f"http {status}")
        self.status = status
        self.retry_after = retry_after


def is_retryable_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """`Retry-After` as seconds: delta-seconds or an HTTP-date. Invalid/absent → None."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - (now or datetime.now(UTC))).total_seconds())


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_seconds: float = 0.5
    max_seconds: float = 10.0

    @classmethod
    def from_settings(cls, settings: "Settings") -> "RetryPolicy":
        return cls(
            max_retries=settings.tool_max_retries,
            base_seconds=settings.tool_retry_base_seconds,
            max_seconds=settings.tool_retry_max_seconds,
        )

    def delay(self, attempt: int, retry_after: float | None, rand: Callable[[], float]) -> float:
        """Delay before retry number `attempt` (0-based)."""
        if retry_after is not None:
            return min(self.max_seconds, max(0.0, retry_after))
        return rand() * min(self.max_seconds, self.base_seconds * (2.0**attempt))


def _classify(exc: BaseException) -> tuple[str, int | None, float | None] | None:
    """(code, status, retry_after) for a retryable failure, else None."""
    if isinstance(exc, RetryableHTTP):
        return f"http_{exc.status}", exc.status, exc.retry_after
    if isinstance(exc, httpx.TimeoutException | TimeoutError):
        return "timeout", None, None
    return None


async def with_retry[T](
    op: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    what: str,
    trace_id: UUID,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    rand: Callable[[], float] = random.random,
) -> T:
    """Run `op`, retrying only timeouts / 429 / 5xx. `what` must not contain secrets or URLs
    with query strings: it is logged."""
    attempt = 0
    while True:
        try:
            return await op()
        except Exception as exc:
            info = _classify(exc)
            if info is None:
                raise
            code, status, retry_after = info
            if attempt >= policy.max_retries:
                log.warning(
                    "%s failed after %d attempts (%s)",
                    what,
                    attempt + 1,
                    code,
                    extra={
                        "trace_id": trace_id,
                        "what": what,
                        "attempt": attempt + 1,
                        "status": status,
                        "error_code": code,
                    },
                )
                raise ToolTransient(
                    code, f"{what} still failing after {attempt + 1} attempts"
                ) from exc
            delay = policy.delay(attempt, retry_after, rand)
            attempt += 1
            log.info(
                "retrying %s: attempt=%d delay=%.2fs reason=%s",
                what,
                attempt + 1,
                delay,
                code,
                extra={
                    "trace_id": trace_id,
                    "what": what,
                    "attempt": attempt + 1,
                    "delay": round(delay, 3),
                    "status": status,
                    "error_code": code,
                },
            )
            await sleep(delay)
