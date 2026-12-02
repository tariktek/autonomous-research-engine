"""Tavily web search behind `SearchAdapter` (decision D2).

The request/response shape follows Tavily's `/search` REST API (Bearer auth, JSON body,
`results[]` with url/title/content/score and optional published_date). Unknown response fields
are ignored; a response that does not fit is a permanent `search_bad_response` error.
The API key is only ever placed in the Authorization header: never logged, never in errors.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from functools import partial
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from app.schemas.evidence import SearchHit
from app.tools.extract import parse_date
from app.tools.fetch import USER_AGENT, NonClosingTransport
from app.tools.ports import ToolPermanent
from app.tools.retry import (
    RetryableHTTP,
    RetryPolicy,
    is_retryable_status,
    parse_retry_after,
    with_retry,
)
from app.tools.urls import is_valid_http_url

log = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class _TavilyResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str
    title: str | None = None
    content: str | None = None
    score: float | None = None
    published_date: str | None = None


class _TavilyResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[_TavilyResult] = Field(default_factory=list)


class TavilySearch:
    provider = "tavily"

    def __init__(
        self,
        api_key: SecretStr,
        *,
        policy: RetryPolicy | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
        endpoint: str = TAVILY_SEARCH_URL,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        if not api_key.get_secret_value():
            raise ValueError("Tavily API key is empty")
        self._key = api_key
        self._policy = policy or RetryPolicy()
        self._transport = NonClosingTransport(transport) if transport is not None else None
        self._timeout = timeout
        self._endpoint = endpoint
        self._sleep = sleep

    def __repr__(self) -> str:
        return "TavilySearch(api_key=**********)"

    async def search(self, query: str, *, max_results: int, trace_id: UUID) -> list[SearchHit]:
        payload = {
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        data = await with_retry(
            partial(self._post, payload),
            self._policy,
            what="search:tavily",
            trace_id=trace_id,
            sleep=self._sleep,
        )
        try:
            parsed = _TavilyResponse.model_validate(data)
        except ValidationError as exc:
            raise ToolPermanent(
                "search_bad_response", "Tavily response did not match the schema"
            ) from exc

        hits: list[SearchHit] = []
        dropped = 0
        for item in parsed.results:
            url = item.url.strip()
            if not is_valid_http_url(url):
                dropped += 1  # unparseable / non-http(s) / overlong: never reaches the Researcher
                continue
            hits.append(
                SearchHit(
                    url=url,
                    title=(item.title or "").strip(),
                    snippet=(item.content or "").strip(),
                    published_at=_date(item.published_date),
                    provider=self.provider,
                    query=query,
                    rank=len(hits) + 1,
                    score=item.score,
                )
            )
            if len(hits) >= max_results:
                break
        log.info(
            "search returned %d hits (%d invalid URLs dropped)",
            len(hits),
            dropped,
            extra={"trace_id": trace_id, "provider": self.provider, "status": "ok"},
        )
        return hits

    async def _post(self, payload: dict[str, object]) -> object:
        headers = {
            "Authorization": f"Bearer {self._key.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        async with httpx.AsyncClient(
            transport=self._transport, trust_env=False, timeout=self._timeout
        ) as client:
            try:
                response = await client.post(self._endpoint, json=payload, headers=headers)
            except httpx.TimeoutException:
                raise
            except (httpx.HTTPError, httpx.StreamError, httpx.InvalidURL) as exc:
                # TransportError, DecodingError, protocol errors: never escape unmapped.
                raise ToolPermanent("search_network_error", type(exc).__name__) from exc
        status = response.status_code
        if is_retryable_status(status):
            raise RetryableHTTP(status, parse_retry_after(response.headers.get("retry-after")))
        if status in (401, 403):
            raise ToolPermanent("search_auth", "Tavily rejected the API key")
        if status in (432, 433):  # Tavily: plan / pay-as-you-go limit reached
            raise ToolPermanent("search_quota", f"Tavily usage limit reached ({status})")
        if status != 200:
            raise ToolPermanent(f"search_http_{status}", f"Tavily answered {status}")
        try:
            return response.json()
        except ValueError as exc:
            raise ToolPermanent("search_bad_response", "Tavily response is not JSON") from exc


def _date(value: str | None) -> datetime | None:
    return parse_date(value) if value else None
