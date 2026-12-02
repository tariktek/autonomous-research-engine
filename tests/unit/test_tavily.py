"""D2: Tavily SearchAdapter against httpx.MockTransport (+ one live test, skipped without a key)."""

import json
import logging
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.tools.factory import build_extractor, build_fetcher, build_search
from app.tools.fake import FakeFetcher, FakeSearch
from app.tools.fetch import SafeFetcher
from app.tools.ports import ToolPermanent, ToolTransient
from app.tools.retry import RetryPolicy
from app.tools.tavily import TAVILY_SEARCH_URL, TavilySearch

TRACE = uuid.uuid4()
KEY = "tvly-test-SECRET-123"


async def no_sleep(_s: float) -> None:
    return None


def tavily(
    handler: Callable[[httpx.Request], httpx.Response], requests: list[httpx.Request]
) -> TavilySearch:
    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    return TavilySearch(
        SecretStr(KEY),
        policy=RetryPolicy(max_retries=2, base_seconds=0.0),
        transport=httpx.MockTransport(record),
        sleep=no_sleep,
    )


RESPONSE = {
    "query": "esp32 s3 sram",
    "answer": None,
    "results": [
        {
            "url": "https://www.espressif.com/en/products/socs/esp32-s3",
            "title": " ESP32-S3 ",
            "content": "512 KB of SRAM ...",
            "score": 0.91,
            "raw_content": None,
            "published_date": "2025-06-01T00:00:00Z",
        },
        {"url": "ftp://files.example/x.pdf", "title": "ftp", "content": "x", "score": 0.5},
        {"url": "javascript:alert(1)", "title": "js", "content": "x", "score": 0.4},
        {"url": "https://docs.example.org/esp", "title": None, "content": None, "score": 0.3},
    ],
    "response_time": 0.8,
}


async def test_d2_tavily_request_shape_and_hit_mapping() -> None:
    requests: list[httpx.Request] = []
    search = tavily(lambda _r: httpx.Response(200, json=RESPONSE), requests)
    hits = await search.search("esp32 s3 sram", max_results=5, trace_id=TRACE)

    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == TAVILY_SEARCH_URL
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "query": "esp32 s3 sram",
        "max_results": 5,
        "search_depth": "basic",
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
    }
    assert [h.url for h in hits] == [
        "https://www.espressif.com/en/products/socs/esp32-s3",
        "https://docs.example.org/esp",
    ]
    assert [h.rank for h in hits] == [1, 2]  # ranks are contiguous after dropping bad URLs
    first = hits[0]
    assert first.title == "ESP32-S3"
    assert first.snippet == "512 KB of SRAM ..."
    assert first.score == 0.91
    assert first.provider == "tavily"
    assert first.query == "esp32 s3 sram"
    assert first.published_at == datetime(2025, 6, 1, tzinfo=UTC)
    assert hits[1].title == "" and hits[1].snippet == "" and hits[1].published_at is None


async def test_sec04_tavily_drops_malformed_urls() -> None:
    """LOW-6: a hit with an unparseable URL is dropped here instead of crashing the sub-task
    later in normalize_url (ValueError from urllib's port parsing)."""
    bad = [
        "http://x:99999/",
        "http://x:abc/",
        "http://[::1/",
        "http://[zzz]/",
        "https:///no-host",
        "https://exa mple.com/",
        "https://example.com/" + "a" * 3000,
        "mailto:a@b.example",
    ]
    data = {
        "results": [{"url": u, "score": 0.9} for u in bad]
        + [{"url": "https://ok.example/page", "score": 0.1}]
    }
    hits = await tavily(lambda _r: httpx.Response(200, json=data), []).search(
        "q", max_results=5, trace_id=TRACE
    )
    assert [(h.url, h.rank) for h in hits] == [("https://ok.example/page", 1)]


async def test_t08_tavily_decoding_error_is_mapped() -> None:
    def broken(_r: httpx.Request) -> httpx.Response:
        raise httpx.DecodingError("bad gzip")

    with pytest.raises(ToolPermanent) as info:
        await tavily(broken, []).search("q", max_results=3, trace_id=TRACE)
    assert info.value.code == "search_network_error"


async def test_d2_tavily_respects_max_results() -> None:
    many = {"results": [{"url": f"https://e{i}.example/", "score": 0.1} for i in range(10)]}
    hits = await tavily(lambda _r: httpx.Response(200, json=many), []).search(
        "q", max_results=3, trace_id=TRACE
    )
    assert len(hits) == 3


@pytest.mark.parametrize("status", [401, 403])
async def test_d2_tavily_auth_error_is_permanent_and_hides_key(status: int) -> None:
    requests: list[httpx.Request] = []
    search = tavily(lambda _r: httpx.Response(status, json={"detail": "bad key"}), requests)
    with pytest.raises(ToolPermanent) as info:
        await search.search("q", max_results=3, trace_id=TRACE)
    assert info.value.code == "search_auth"
    assert KEY not in str(info.value) and KEY not in repr(search)
    assert len(requests) == 1


@pytest.mark.parametrize(("status", "code"), [(400, "search_http_400"), (432, "search_quota")])
async def test_t04_or03_tavily_4xx_not_retried(status: int, code: str) -> None:
    requests: list[httpx.Request] = []
    search = tavily(lambda _r: httpx.Response(status, json={}), requests)
    with pytest.raises(ToolPermanent) as info:
        await search.search("q", max_results=3, trace_id=TRACE)
    assert info.value.code == code
    assert len(requests) == 1


async def test_t04_or03_tavily_429_then_success() -> None:
    statuses = iter([429, 200])

    def handler(_r: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status == 429:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, json=RESPONSE)

    requests: list[httpx.Request] = []
    hits = await tavily(handler, requests).search("q", max_results=5, trace_id=TRACE)
    assert len(requests) == 2 and len(hits) == 2


async def test_t04_or03_tavily_5xx_exhausts_retries() -> None:
    requests: list[httpx.Request] = []
    search = tavily(lambda _r: httpx.Response(502), requests)
    with pytest.raises(ToolTransient) as info:
        await search.search("q", max_results=3, trace_id=TRACE)
    assert info.value.code == "http_502"
    assert len(requests) == 3


async def test_t04_or03_tavily_timeout_retried() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow")

    requests: list[httpx.Request] = []
    with pytest.raises(ToolTransient) as info:
        await tavily(handler, requests).search("q", max_results=3, trace_id=TRACE)
    assert info.value.code == "timeout"
    assert len(requests) == 3


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"<html>not json</html>"),
        httpx.Response(200, json={"results": "nope"}),
        httpx.Response(200, json={"results": [{"title": "no url"}]}),
    ],
)
async def test_d2_tavily_malformed_response_is_permanent(response: httpx.Response) -> None:
    with pytest.raises(ToolPermanent) as info:
        await tavily(lambda _r: response, []).search("q", max_results=3, trace_id=TRACE)
    assert info.value.code == "search_bad_response"


async def test_d2_tavily_key_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    statuses = iter([503, 200])

    def handler(_r: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, json=RESPONSE if status == 200 else {})

    with caplog.at_level(logging.DEBUG):
        await tavily(handler, []).search("q", max_results=3, trace_id=TRACE)
    assert KEY not in caplog.text
    for record in caplog.records:
        assert KEY not in str(record.__dict__)


def test_d2_tavily_rejects_empty_key() -> None:
    with pytest.raises(ValueError):
        TavilySearch(SecretStr(""))


# ------------------------------------------------------------------------- factory


def test_d2_factory_fake_mode_never_uses_network() -> None:
    settings = Settings(search_provider="fake")
    assert isinstance(build_search(settings), FakeSearch)
    assert isinstance(build_fetcher(settings), FakeFetcher)
    assert callable(build_extractor(settings))


def test_d2_factory_tavily_mode() -> None:
    settings = Settings(search_provider="tavily", tavily_api_key=SecretStr(KEY))
    search = build_search(settings)
    assert isinstance(search, TavilySearch)
    assert search.provider == "tavily"
    fetcher = build_fetcher(settings)
    assert isinstance(fetcher, SafeFetcher)


@pytest.mark.parametrize("key", [None, SecretStr(""), SecretStr("   ")])
def test_d2_factory_tavily_requires_key(key: SecretStr | None) -> None:
    settings = Settings(search_provider="tavily", tavily_api_key=key)
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        build_search(settings)


# ---------------------------------------------------------------------------- live


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("TAVILY_API_KEY"), reason="TAVILY_API_KEY not set")
async def test_live_tavily_search_returns_hits() -> None:
    search = TavilySearch(SecretStr(os.environ["TAVILY_API_KEY"]))
    hits = await search.search("ESP32-S3 SRAM size", max_results=3, trace_id=uuid.uuid4())
    assert 1 <= len(hits) <= 3
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.url.startswith(("http://", "https://")) for h in hits)
    assert all(h.provider == "tavily" for h in hits)
