"""T-04 / OR-03: bounded retry only for timeout / 429 / 5xx, with jitter and Retry-After."""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from app.config import Settings
from app.tools.ports import ToolPermanent, ToolTransient
from app.tools.retry import RetryableHTTP, RetryPolicy, parse_retry_after, with_retry

TRACE = uuid.uuid4()


class Recorder:
    def __init__(self) -> None:
        self.sleeps: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


def scripted(*outcomes: object):
    """Op that raises/returns the given outcomes in order and counts calls."""
    calls = {"n": 0}

    async def op() -> object:
        outcome = outcomes[calls["n"]]
        calls["n"] += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return op, calls


async def test_t04_or03_429_with_retry_after_then_success() -> None:
    rec = Recorder()
    op, calls = scripted(RetryableHTTP(429, retry_after=3.0), "ok")
    result = await with_retry(
        op, RetryPolicy(), what="test", trace_id=TRACE, sleep=rec.sleep, rand=lambda: 0.5
    )
    assert result == "ok"
    assert calls["n"] == 2
    assert rec.sleeps == [3.0]  # Retry-After honoured, not the jittered backoff


async def test_t04_or03_timeout_is_retried() -> None:
    rec = Recorder()
    op, calls = scripted(httpx.ReadTimeout("slow"), TimeoutError(), "ok")
    result = await with_retry(
        op, RetryPolicy(), what="test", trace_id=TRACE, sleep=rec.sleep, rand=lambda: 1.0
    )
    assert result == "ok"
    assert calls["n"] == 3
    assert len(rec.sleeps) == 2


async def test_t04_or03_503_three_times_gives_transient_after_three_attempts() -> None:
    rec = Recorder()
    op, calls = scripted(RetryableHTTP(503), RetryableHTTP(503), RetryableHTTP(503), "never")
    with pytest.raises(ToolTransient) as info:
        await with_retry(op, RetryPolicy(max_retries=2), what="t", trace_id=TRACE, sleep=rec.sleep)
    assert calls["n"] == 3  # 1 attempt + 2 retries
    assert info.value.code == "http_503"
    assert info.value.retryable is True
    assert len(rec.sleeps) == 2


async def test_t04_or03_persistent_4xx_not_retried() -> None:
    rec = Recorder()
    op, calls = scripted(ToolPermanent("http_400", "bad request"), "never")
    with pytest.raises(ToolPermanent):
        await with_retry(op, RetryPolicy(), what="t", trace_id=TRACE, sleep=rec.sleep)
    assert calls["n"] == 1
    assert rec.sleeps == []


async def test_t04_or03_other_exceptions_propagate_unchanged() -> None:
    op, calls = scripted(ValueError("boom"))
    with pytest.raises(ValueError):
        await with_retry(op, RetryPolicy(), what="t", trace_id=TRACE, sleep=Recorder().sleep)
    assert calls["n"] == 1


async def test_t04_or03_retry_after_is_capped() -> None:
    rec = Recorder()
    op, _ = scripted(RetryableHTTP(429, retry_after=3600.0), "ok")
    await with_retry(op, RetryPolicy(max_seconds=10.0), what="t", trace_id=TRACE, sleep=rec.sleep)
    assert rec.sleeps == [10.0]


async def test_t04_or03_full_jitter_exponential_backoff() -> None:
    rec = Recorder()
    rands = iter([0.5, 0.25])
    op, _ = scripted(RetryableHTTP(500), RetryableHTTP(502), "ok")
    policy = RetryPolicy(max_retries=2, base_seconds=1.0, max_seconds=10.0)
    await with_retry(
        op, policy, what="t", trace_id=TRACE, sleep=rec.sleep, rand=lambda: next(rands)
    )
    # attempt 0: 0.5 * min(10, 1*2^0) ; attempt 1: 0.25 * min(10, 1*2^1)
    assert rec.sleeps == [0.5, 0.5]


def test_t04_or03_backoff_never_exceeds_max() -> None:
    policy = RetryPolicy(base_seconds=1.0, max_seconds=4.0)
    assert policy.delay(10, None, lambda: 1.0) == 4.0
    assert policy.delay(0, None, lambda: 0.0) == 0.0


async def test_t04_or03_zero_retries_fails_on_first_transient() -> None:
    op, calls = scripted(RetryableHTTP(429))
    with pytest.raises(ToolTransient):
        await with_retry(
            op, RetryPolicy(max_retries=0), what="t", trace_id=TRACE, sleep=Recorder().sleep
        )
    assert calls["n"] == 1


def test_t04_or03_parse_retry_after_forms() -> None:
    now = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("soon") is None
    when = format_datetime(now + timedelta(seconds=30), usegmt=True)
    assert parse_retry_after(when, now=now) == pytest.approx(30.0)
    past = format_datetime(now - timedelta(seconds=30), usegmt=True)
    assert parse_retry_after(past, now=now) == 0.0


def test_t04_or03_policy_from_settings() -> None:
    s = Settings(tool_max_retries=1, tool_retry_base_seconds=0.1, tool_retry_max_seconds=2.0)
    assert RetryPolicy.from_settings(s) == RetryPolicy(1, 0.1, 2.0)


async def test_t04_or03_retry_logs_structured_context(caplog: pytest.LogCaptureFixture) -> None:
    op, _ = scripted(RetryableHTTP(503), "ok")
    with caplog.at_level(logging.INFO, logger="app.tools.retry"):
        await with_retry(op, RetryPolicy(), what="fetch", trace_id=TRACE, sleep=Recorder().sleep)
    record = next(r for r in caplog.records if r.getMessage().startswith("retrying"))
    assert record.trace_id == TRACE  # type: ignore[attr-defined]
    assert record.what == "fetch"  # type: ignore[attr-defined]
    assert record.attempt == 2  # type: ignore[attr-defined]
    assert record.status == 503  # type: ignore[attr-defined]
