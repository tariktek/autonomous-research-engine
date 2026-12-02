"""Shared fakes for researcher tests: a minimal paragraph extractor (the real HTML/PDF extractor
is built separately), instrumented search/fetch wrappers and plan/state builders."""

import asyncio
import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from app.agents.researcher import ResearchDeps
from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.store import InMemoryRunStore
from app.schemas.common import RunStatus, TaskStatus
from app.schemas.evidence import (
    ExtractedDocument,
    ExtractionMethod,
    FetchResult,
    PassageIn,
    SearchHit,
)
from app.schemas.plan import ResearchPlan, SubTask
from app.tools.fake import FakeFetcher, FakeSearch
from app.tools.ports import ExtractionFailed
from app.tools.urls import text_hash

_P = re.compile(r"<p>(.*?)</p>", re.S)
_CANON = re.compile(r'<link rel="canonical" href="([^"]+)"')
_DATE = re.compile(r'<meta property="article:published_time" content="([^"]+)"')
_TITLE = re.compile(r"<title>(.*?)</title>", re.S)


def paragraph_extractor(result: FetchResult) -> ExtractedDocument:
    """Split FakeFetcher HTML into one passage per <p>."""
    page = result.body.decode("utf-8", errors="replace")
    texts = [html.unescape(t).strip() for t in _P.findall(page)]
    texts = [t for t in texts if t]
    if not texts:
        raise ExtractionFailed("empty_document", "no paragraphs")
    passages = [
        PassageIn(locator=f"p{i}", text=t, passage_hash=text_hash(t)) for i, t in enumerate(texts)
    ]
    canon = _CANON.search(page)
    date = _DATE.search(page)
    title = _TITLE.search(page)
    return ExtractedDocument(
        method=ExtractionMethod.HTML,
        title=html.unescape(title.group(1)) if title else None,
        canonical_url=html.unescape(canon.group(1)) if canon else None,
        published_at=datetime.fromisoformat(date.group(1)) if date else None,
        content_hash=text_hash("\n".join(texts)),
        passages=passages,
    )


@dataclass
class Tracker:
    """Records in-flight tool calls and an ordered log shared with the run store."""

    in_flight: int = 0
    max_in_flight: int = 0
    log: list[tuple[str, str]] = field(default_factory=list)

    def enter(self, kind: str, key: str) -> None:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.log.append((kind, key))

    def leave(self) -> None:
        self.in_flight -= 1


class SlowSearch:
    provider = "fake"

    def __init__(self, inner: FakeSearch, tracker: Tracker, delay: float = 0.01) -> None:
        self.inner, self.tracker, self.delay = inner, tracker, delay

    async def search(self, query: str, *, max_results: int, trace_id: UUID) -> list[SearchHit]:
        self.tracker.enter("search", query)
        try:
            await asyncio.sleep(self.delay)
            return await self.inner.search(query, max_results=max_results, trace_id=trace_id)
        finally:
            self.tracker.leave()


class SlowFetcher:
    def __init__(self, inner: FakeFetcher, tracker: Tracker, delay: float = 0.01) -> None:
        self.inner, self.tracker, self.delay = inner, tracker, delay

    async def fetch(self, url: str, *, trace_id: UUID) -> FetchResult:
        self.tracker.enter("fetch", url)
        try:
            await asyncio.sleep(self.delay)
            return await self.inner.fetch(url, trace_id=trace_id)
        finally:
            self.tracker.leave()


class LoggingRunStore(InMemoryRunStore):
    """InMemoryRunStore that mirrors events into a Tracker log and can run a hook on emit."""

    def __init__(self, tracker: Tracker | None = None) -> None:
        super().__init__()
        self.tracker = tracker
        self.on_emit: Any = None

    async def emit(self, run_id: UUID, event_type: str, payload: dict[str, Any]) -> None:
        await super().emit(run_id, event_type, payload)
        if self.tracker is not None:
            self.tracker.log.append((event_type, str(payload.get("task_id", ""))))
        if self.on_emit is not None:
            self.on_emit(run_id, event_type, payload)


def subtask(tid: str, *queries: str, depends_on: tuple[str, ...] = ()) -> SubTask:
    return SubTask(
        id=tid,
        question=f"What measurements are reported for {tid} topic?",
        search_queries=list(queries) or [f"{tid} benchmark"],
        depends_on=list(depends_on),
        done_criteria="numbers with conditions",
        expected_output="table rows",
    )


def plan_of(*tasks: SubTask) -> ResearchPlan:
    return ResearchPlan(scope_notes="test", subtasks=list(tasks))


def researching(make_state: Any, plan: ResearchPlan, **overrides: Any) -> Any:
    return make_state(
        status=RunStatus.RESEARCHING,
        plan=plan,
        task_status={t.id: TaskStatus.PENDING for t in plan.subtasks},
        **overrides,
    )


def deps_with(
    search: Any = None,
    fetcher: Any = None,
    evidence: InMemoryEvidenceStore | None = None,
    **kw: Any,
) -> ResearchDeps:
    return ResearchDeps(
        search=search or FakeSearch(),
        fetcher=fetcher or FakeFetcher(),
        extractor=paragraph_extractor,
        evidence=evidence or InMemoryEvidenceStore(),
        **kw,
    )
