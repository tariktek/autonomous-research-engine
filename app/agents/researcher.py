"""Researcher agent: one sub-task + tool budget → sources and evidence passages.

Tool permission: search + fetch (+ the local text extractor). The Researcher does NOT call the
LLM and never writes a report or a summary. Fetched text is untrusted data: it is extracted,
scored lexically (app/agents/relevance.py) and stored verbatim as evidence, never interpreted.

Every search/fetch goes through `ResearchContext.before_tool_call()` (lease, cancel, time and
tool budget; see app/graph/budget.py) and carries its own `trace_id`.

Citation integrity (EV-01, SEC-02): a page's `<link rel=canonical>` is used as a dedup key only
when it points at the same site as the fetched URL, and fetched passages are never attached to a
stored FETCHED source whose content hash differs. Otherwise one page could plant passages under
another source's id and inherit its trust.

Errors, notes and event payloads produced here carry fixed text, codes, ids and counts only:
never URLs, hostnames, titles or tool exception messages (those are server/page controlled).
"""

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

from app.agents.relevance import select_passages
from app.agents.source_quality import (
    MAX_TRUST_REASON,
    assess_source,
    matching_preference,
    same_site,
)
from app.graph.budget import Clock, ToolGate, ToolGuard, utcnow
from app.graph.evidence_store import EvidenceStorePort
from app.graph.store import LeaseLost
from app.schemas.agent import AgentResult
from app.schemas.common import ErrorInfo, Usage
from app.schemas.evidence import (
    MAX_PASSAGE_CHARS,
    ExtractedDocument,
    ExtractionMethod,
    FetchResult,
    PassageIn,
    SearchHit,
    SourceIn,
    SourceRecord,
    SourceStatus,
    TaskResearchResult,
)
from app.schemas.plan import SubTask
from app.textsafe import strip_unsafe
from app.tools.ports import Extractor, Fetcher, SearchAdapter, ToolBlocked, ToolError
from app.tools.urls import is_valid_http_url, normalize_url, text_hash

if TYPE_CHECKING:
    from app.config import Settings

log = logging.getLogger(__name__)

NODE = "researcher"
MAX_QUERIES_PER_TASK = 3
NOT_STARTED = "not_started"
INTERNAL_ERROR = "internal_error"
DEDUP_CONTENT_MISMATCH = "dedup_content_mismatch"
_CODE_UNSAFE = re.compile(r"[^a-z0-9_.-]+")


def safe_code(code: str) -> str:
    """Tool error codes are ours, but keep them to a short `[a-z0-9_.-]` token anyway before they
    reach errors_json, the API or a prompt."""
    return _CODE_UNSAFE.sub("_", code.lower())[:64].strip("_") or "tool_error"


def usable_url(url: str) -> bool:
    """An absolute http(s) URL with a host that `normalize_url` accepts. Malformed URLs (bad
    port, broken IPv6 literal, other schemes, whitespace) are skipped instead of crashing the
    task. Not an SSRF check: the fetcher still applies its own policy."""
    if not is_valid_http_url(url):
        return False
    try:
        normalize_url(url)  # the dedup key; must not raise later in rank_hits or the store
    except ValueError:
        return False
    return True


def trusted_canonical(canonical_url: str | None, final_url: str) -> str | None:
    """The page's canonical URL if it may serve as a dedup key: a usable http(s) URL on the same
    host or registrable domain as the URL actually fetched. A cross-site canonical is dropped so
    `evil.example` cannot claim to be `arxiv.org/abs/...` (EV-01, SEC-02)."""
    if not canonical_url or not usable_url(canonical_url):
        return None
    return canonical_url if same_site(canonical_url, final_url) else None


@dataclass(frozen=True)
class ResearchDeps:
    """Everything the research stage may touch: search, fetch, extract, evidence store."""

    search: SearchAdapter
    fetcher: Fetcher
    extractor: Extractor
    evidence: EvidenceStorePort
    search_max_results: int = 5
    sources_per_task: int = 3
    passages_per_source: int = 4
    clock: Clock = utcnow

    @classmethod
    def from_settings(
        cls,
        settings: "Settings",
        *,
        search: SearchAdapter,
        fetcher: Fetcher,
        extractor: Extractor,
        evidence: EvidenceStorePort,
    ) -> "ResearchDeps":
        return cls(
            search=search,
            fetcher=fetcher,
            extractor=extractor,
            evidence=evidence,
            search_max_results=settings.search_max_results,
            sources_per_task=settings.research_sources_per_task,
            passages_per_source=settings.research_passages_per_source,
        )


@dataclass(frozen=True)
class ResearchContext:
    """Per-node context shared by all sub-tasks of one researcher run."""

    run_id: UUID
    deps: ResearchDeps
    guard: ToolGuard
    source_preferences: Sequence[str] = field(default_factory=tuple)
    round: int = 0  # research round the results are saved under (RunState.round)

    async def before_tool_call(self, task_key: str | None = None) -> ToolGate:
        """Lease/cancel → time limit → reserve one tool call. Returns whether to proceed."""
        return await self.guard.before_tool_call(task_key)

    def now(self) -> datetime:
        return self.deps.clock()


FetchOutcome = Literal["fetched", "snippet", "unreachable", "blocked", "content_mismatch"]


@dataclass
class _TaskRun:
    task: SubTask
    ctx: ResearchContext
    tool_calls: int = 0
    errors: list[ErrorInfo] = field(default_factory=list)
    source_ids: list[UUID] = field(default_factory=list)
    evidence_ids: list[UUID] = field(default_factory=list)
    outcomes: list[FetchOutcome] = field(default_factory=list)
    stop: ToolGate | None = None
    skipped_hits: int = 0

    def _log(self, msg: str, trace_id: UUID, started: float, status: str, **extra: object) -> None:
        log.info(
            msg,
            extra={
                "run_id": self.ctx.run_id,
                "task_id": self.task.id,
                "trace_id": trace_id,
                "node": NODE,
                "duration_ms": int((time.monotonic() - started) * 1000),
                "status": status,
                **extra,
            },
        )

    def _error(self, code: str, what: str, *, retryable: bool = False) -> None:
        """Record an error with a fixed message: `what` is a constant, `code` a safe token."""
        self.errors.append(
            ErrorInfo(code=code, message=f"{what}: {code}", node=NODE, retryable=retryable)
        )

    async def _gate(self) -> bool:
        gate = await self.ctx.before_tool_call(self.task.id)
        if not gate.proceed:
            self.stop = gate
            return False
        self.tool_calls += 1
        return True

    # ------------------------------------------------------------------ search

    async def search(self) -> tuple[list[SearchHit], int, int]:
        """Run the task's queries. Returns (hits, succeeded, failed)."""
        deps = self.ctx.deps
        hits: list[SearchHit] = []
        ok = failed = 0
        for query in self.task.search_queries[:MAX_QUERIES_PER_TASK]:
            if not await self._gate():
                break
            trace_id = uuid4()
            started = time.monotonic()
            try:
                found = await deps.search.search(
                    query, max_results=deps.search_max_results, trace_id=trace_id
                )
            except ToolError as exc:
                failed += 1
                code = safe_code(exc.code)
                self._error(code, "search failed", retryable=exc.retryable)
                self._log("search failed", trace_id, started, "error", error_code=code)
                continue
            ok += 1
            hits.extend(found)
            self._log("search done", trace_id, started, "ok", provider=deps.search.provider)
        return hits, ok, failed

    # ------------------------------------------------------------------- fetch

    async def fetch_and_store(self, hit: SearchHit) -> None:
        deps = self.ctx.deps
        trace_id = uuid4()
        started = time.monotonic()
        try:
            result = await deps.fetcher.fetch(hit.url, trace_id=trace_id)
            doc = await asyncio.to_thread(deps.extractor, result)
        except ToolBlocked as exc:
            code = safe_code(exc.code)
            self._error(code, "fetch blocked", retryable=exc.retryable)
            self._log("fetch blocked", trace_id, started, "blocked", error_code=code)
            await self._store_failed(hit, SourceStatus.BLOCKED, code)
            self.outcomes.append("blocked")
            return
        except ToolError as exc:
            # Includes ExtractionFailed (e.g. "extract_timeout" from the isolated extractor):
            # the search snippet is kept as SNIPPET_ONLY evidence when there is one.
            code = safe_code(exc.code)
            self._error(code, "fetch failed", retryable=exc.retryable)
            self._log("fetch failed", trace_id, started, "error", error_code=code)
            self.outcomes.append(await self._store_snippet_or_unreachable(hit, code))
            return
        except LeaseLost:
            raise
        except Exception:
            # A bug in a tool adapter must not take down the whole task (or its siblings).
            log.exception(
                "fetch/extract crashed",
                extra={"run_id": self.ctx.run_id, "task_id": self.task.id, "trace_id": trace_id},
            )
            self._error("tool_internal_error", "fetch failed")
            self.outcomes.append(await self._store_snippet_or_unreachable(hit, INTERNAL_ERROR))
            return
        self._log("fetch done", trace_id, started, "ok")
        self.outcomes.append(await self._store_fetched(hit, result, doc))

    async def _store_fetched(
        self, hit: SearchHit, result: FetchResult, doc: ExtractedDocument
    ) -> FetchOutcome:
        deps = self.ctx.deps
        quality = assess_source(
            hit.url, result.final_url, doc, hit, self.ctx.source_preferences, self.ctx.now()
        )
        canonical = trusted_canonical(doc.canonical_url, result.final_url)
        trust_reason = quality.trust_reason
        if doc.canonical_url and canonical is None:
            trust_reason = _append_reason(trust_reason, "canonical URL on another site ignored")
        source = SourceIn(
            url=hit.url,
            final_url=result.final_url,
            canonical_url=canonical,
            title=(doc.title or hit.title or None),
            provider=hit.provider,
            query=hit.query,
            status=SourceStatus.FETCHED,
            kind=quality.kind,
            trust_reason=trust_reason,
            published_at=quality.published_at,
            date_reason=quality.date_reason,
            retrieved_at=result.retrieved_at,
            content_type=result.content_type,
            content_hash=doc.content_hash,
            extraction_method=doc.method,
        )
        record, created = await deps.evidence.add_source(self.ctx.run_id, source)
        if (
            not created
            and record.status == SourceStatus.FETCHED
            and record.content_hash != doc.content_hash
        ):
            # Deduped (by URL) onto a stored document with different text. Attaching these
            # passages would cite them under the other record's URL, hash and trust; skip them.
            self._error(DEDUP_CONTENT_MISMATCH, "fetched source not attached")
            return "content_mismatch"
        self._track_source(record)
        selected = select_passages(doc.passages, self.task, deps.passages_per_source)
        if selected:
            ids = await deps.evidence.add_passages(
                self.ctx.run_id, record.id, self.task.id, selected
            )
            self._add_evidence(ids)
        return "fetched"

    async def _store_failed(self, hit: SearchHit, status: SourceStatus, code: str) -> SourceRecord:
        quality = assess_source(
            hit.url, None, None, hit, self.ctx.source_preferences, self.ctx.now()
        )
        source = SourceIn(
            url=hit.url,
            title=hit.title or None,
            provider=hit.provider,
            query=hit.query,
            status=status,
            kind=quality.kind,
            trust_reason=quality.trust_reason,
            published_at=quality.published_at,
            date_reason=quality.date_reason,
            retrieved_at=self.ctx.now(),
            extraction_method=(
                ExtractionMethod.SNIPPET if status == SourceStatus.SNIPPET_ONLY else None
            ),
            error_code=code,
        )
        record, _ = await self.ctx.deps.evidence.add_source(self.ctx.run_id, source)
        self._track_source(record)
        return record

    async def _store_snippet_or_unreachable(self, hit: SearchHit, code: str) -> FetchOutcome:
        snippet = " ".join(strip_unsafe(hit.snippet).split())[:MAX_PASSAGE_CHARS]
        if not snippet:
            await self._store_failed(hit, SourceStatus.UNREACHABLE, code)
            return "unreachable"
        record = await self._store_failed(hit, SourceStatus.SNIPPET_ONLY, code)
        if record.status != SourceStatus.SNIPPET_ONLY:
            # Deduped onto a source another task already fetched (or one that failed without a
            # snippet); do not attach a snippet passage to it.
            return "unreachable"
        passage = PassageIn(locator="snippet", text=snippet, passage_hash=text_hash(snippet))
        ids = await self.ctx.deps.evidence.add_passages(
            self.ctx.run_id, record.id, self.task.id, [passage]
        )
        self._add_evidence(ids)
        return "snippet"

    def _track_source(self, record: SourceRecord) -> None:
        if record.id not in self.source_ids:
            self.source_ids.append(record.id)

    def _add_evidence(self, ids: list[UUID]) -> None:
        for i in ids:
            if i not in self.evidence_ids:
                self.evidence_ids.append(i)


def rank_hits(hits: Sequence[SearchHit], preferences: Sequence[str], limit: int) -> list[SearchHit]:
    """Merge hits by normalized URL and rank them: user-preferred domains first, then best rank,
    then best provider score, then first appearance."""
    best: dict[str, tuple[SearchHit, int]] = {}
    for idx, hit in enumerate(hits):
        if not usable_url(hit.url):
            continue  # malformed or non-http(s): never fetched, never a dedup key
        key = normalize_url(hit.url)
        current = best.get(key)
        if current is None:
            best[key] = (hit, idx)
            continue
        old, first_idx = current
        better = (hit.rank, -(hit.score or 0.0)) < (old.rank, -(old.score or 0.0))
        chosen = hit if better else old
        if not chosen.snippet and (hit.snippet or old.snippet):
            chosen = chosen.model_copy(update={"snippet": hit.snippet or old.snippet})
        best[key] = (chosen, first_idx)

    def sort_key(item: tuple[SearchHit, int]) -> tuple[bool, int, float, int]:
        hit, first_idx = item
        preferred = matching_preference(hit.url, preferences) is not None
        return (not preferred, hit.rank, -(hit.score or 0.0), first_idx)

    return [hit for hit, _ in sorted(best.values(), key=sort_key)[:limit]]


def _append_reason(reason: str, extra: str) -> str:
    text = f"{reason}; {extra}"
    return text if len(text) <= MAX_TRUST_REASON else text[: MAX_TRUST_REASON - 3] + "..."


def _note(run: _TaskRun, hits: int) -> str | None:
    """Fixed phrases, counts and our own stop reasons only."""
    notes: list[str] = []
    if hits == 0:
        notes.append("no sources")
    elif not run.evidence_ids:
        notes.append("no usable evidence in sources")
    elif "fetched" not in run.outcomes and "snippet" in run.outcomes:
        notes.append("only snippets found")
    if run.skipped_hits:
        notes.append(f"skipped {run.skipped_hits} search hit(s) with an invalid URL")
    if mismatched := run.outcomes.count("content_mismatch"):
        notes.append(f"{mismatched} source(s) not attached: content differs from stored source")
    if run.stop is not None:
        notes.append(f"stopped early: {run.stop.reason}")
    return "; ".join(notes) or None


def _crashed(run: _TaskRun) -> AgentResult[TaskResearchResult]:
    """A task that crashed keeps what it already did: tool calls, sources and evidence."""
    errors = [
        *run.errors,
        ErrorInfo(code=INTERNAL_ERROR, message="research task crashed", node=NODE),
    ]
    output = TaskResearchResult(
        task_key=run.task.id,
        round=run.ctx.round,
        status="FAILED",
        queries=[],
        source_ids=run.source_ids,
        evidence_ids=run.evidence_ids,
        usage=Usage(tool_calls=run.tool_calls),
        errors=errors,
        note="internal error",
    )
    return AgentResult[TaskResearchResult](
        status="error",
        run_id=run.ctx.run_id,
        task_id=run.task.id,
        output=output,
        evidence_ids=run.evidence_ids,
        usage=output.usage,
        errors=errors,
    )


async def research_task(task: SubTask, ctx: ResearchContext) -> AgentResult[TaskResearchResult]:
    """Research one sub-task within the shared tool budget.

    Returns status "error" with `output=None` and an error coded `not_started` when the guard
    refused the very first tool call (cancel / limit): the task did not run and stays PENDING.
    A task whose every search call failed is FAILED; otherwise DONE (possibly with a note).
    An unexpected exception (not LeaseLost) gives a FAILED result that still carries the tool
    calls, sources and evidence the task produced before it crashed."""
    run = _TaskRun(task=task, ctx=ctx)
    try:
        return await _research(run)
    except LeaseLost:
        raise
    except Exception:
        log.exception("research task crashed", extra={"run_id": ctx.run_id, "task_id": task.id})
        return _crashed(run)


async def _research(run: _TaskRun) -> AgentResult[TaskResearchResult]:
    task, ctx = run.task, run.ctx
    hits, ok, failed = await run.search()

    if ok == 0 and failed == 0:
        reason = run.stop.reason if run.stop is not None else "no search queries"
        return AgentResult[TaskResearchResult](
            status="error",
            run_id=ctx.run_id,
            task_id=task.id,
            errors=[ErrorInfo(code=NOT_STARTED, message=reason or "stopped", node=NODE)],
        )

    valid = [h for h in hits if usable_url(h.url)]
    run.skipped_hits = len(hits) - len(valid)
    chosen = rank_hits(valid, ctx.source_preferences, ctx.deps.sources_per_task)
    for hit in chosen:
        if not await run._gate():
            break
        await run.fetch_and_store(hit)

    status: Literal["DONE", "FAILED"] = "FAILED" if ok == 0 else "DONE"
    queries = list(task.search_queries[: ok + failed])
    output = TaskResearchResult(
        task_key=task.id,
        round=ctx.round,
        status=status,
        queries=queries,
        source_ids=run.source_ids,
        evidence_ids=run.evidence_ids,
        usage=Usage(tool_calls=run.tool_calls),
        errors=run.errors,
        note=("all search calls failed" if status == "FAILED" else _note(run, len(chosen))),
    )
    return AgentResult[TaskResearchResult](
        status="ok" if status == "DONE" else "error",
        run_id=ctx.run_id,
        task_id=task.id,
        output=output,
        evidence_ids=run.evidence_ids,
        usage=output.usage,
        errors=run.errors,
    )
