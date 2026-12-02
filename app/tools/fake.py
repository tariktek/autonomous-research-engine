"""Offline search + fetch for tests, CI and the no-key demo mode. No network access.

`FakeSearch` returns deterministic hits under https://fake-source.test/ for any query;
`FakeFetcher` serves an HTML page for those URLs whose text repeats the query terms, so the real
extractor and the Researcher's relevance scoring have something to work with. Both accept
scripted overrides (pages, hits or ToolErrors) per URL / query.
"""

import hashlib
import html
from collections import defaultdict
from datetime import UTC, datetime
from urllib.parse import parse_qs, quote_plus, urlsplit
from uuid import UUID

from app.schemas.evidence import FetchResult, SearchHit
from app.tools.ports import ToolError

FAKE_HOST = "fake-source.test"


class FakeSearch:
    provider = "fake"

    def __init__(
        self,
        hits: dict[str, list[SearchHit] | ToolError] | None = None,
        *,
        results_per_query: int = 3,
    ) -> None:
        self._hits = dict(hits or {})
        self._n = results_per_query
        self.calls: list[tuple[str, UUID]] = []

    async def search(self, query: str, *, max_results: int, trace_id: UUID) -> list[SearchHit]:
        self.calls.append((query, trace_id))
        scripted = self._hits.get(query)
        if isinstance(scripted, ToolError):
            raise scripted
        if scripted is not None:
            return scripted[:max_results]
        return [_fake_hit(query, i) for i in range(1, min(self._n, max_results) + 1)]


class FakeFetcher:
    def __init__(
        self,
        pages: dict[str, tuple[str, bytes] | ToolError] | None = None,
    ) -> None:
        """`pages` maps a URL to (content_type, body) or to a ToolError to raise."""
        self._pages = dict(pages or {})
        self.calls: list[tuple[str, UUID]] = []
        self.per_url: dict[str, int] = defaultdict(int)

    async def fetch(self, url: str, *, trace_id: UUID) -> FetchResult:
        self.calls.append((url, trace_id))
        self.per_url[url] += 1
        scripted = self._pages.get(url)
        if isinstance(scripted, ToolError):
            raise scripted
        if scripted is not None:
            content_type, body = scripted
        elif urlsplit(url).hostname == FAKE_HOST:
            content_type, body = "text/html", _fake_page(url)
        else:
            raise ToolError("fake_unknown_url", f"no fake page for {url}")
        return FetchResult(
            requested_url=url,
            final_url=url,
            status_code=200,
            content_type=content_type,
            body=body,
            retrieved_at=datetime.now(UTC),
        )


def _fake_hit(query: str, rank: int) -> SearchHit:
    digest = hashlib.sha256(f"{query}|{rank}".encode()).hexdigest()[:10]
    return SearchHit(
        url=f"https://{FAKE_HOST}/doc/{digest}?q={quote_plus(query)}",
        title=f"Fake source {rank} for {query}",
        snippet=f"Snippet {rank}: notes about {query}.",
        published_at=datetime(2026, 1, rank, tzinfo=UTC),
        provider="fake",
        query=query,
        rank=rank,
        score=round(1.0 - rank * 0.1, 2),
    )


def _fake_page(url: str) -> bytes:
    query = parse_qs(urlsplit(url).query).get("q", ["the topic"])[0]
    q = html.escape(query)
    paragraphs = [
        f"This page discusses {q}. It is a deterministic fake document for offline runs.",
        f"Measurements for {q}: value A is 42 units under condition X (test bench, 2026).",
        f"A limitation of {q} is that results depend on configuration and firmware version.",
        "Unrelated paragraph about the weather, which should score low for relevance.",
    ]
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    page = (
        f"<html><head><title>Fake: {q}</title>"
        f'<link rel="canonical" href="{html.escape(url)}">'
        '<meta property="article:published_time" content="2026-01-15T00:00:00Z">'
        f"</head><body><h1>{q}</h1>{body}</body></html>"
    )
    return page.encode("utf-8")
