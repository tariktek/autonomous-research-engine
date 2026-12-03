"""Researcher agent + node: budget (OR-04, FR-05), cancel (FR-05, T-12), resume (OR-02),
fetch failure handling (EV-01, EV-03, SEC-01) and error isolation."""

import dataclasses
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.agents.researcher import ResearchContext, rank_hits, research_task
from app.graph.budget import ToolGuard
from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.research_node import NO_EVIDENCE_REASON, run_researcher
from app.graph.store import InMemoryRunStore, LeaseLost
from app.schemas.common import RunStatus, TaskStatus, Usage
from app.schemas.evidence import (
    ExtractionMethod,
    SearchHit,
    SourceKind,
    SourceStatus,
    TaskResearchResult,
)
from app.schemas.runs import RunLimits
from app.tools.fake import FakeFetcher, FakeSearch
from app.tools.ports import ExtractionFailed, ToolBlocked, ToolPermanent, ToolTransient
from tests.unit._research_fakes import (
    LoggingRunStore,
    Tracker,
    deps_with,
    plan_of,
    researching,
    subtask,
)


def hit(url: str, query: str, rank: int = 1, snippet: str = "", **kw: object) -> SearchHit:
    return SearchHit.model_validate(
        {"url": url, "query": query, "rank": rank, "snippet": snippet, "provider": "fake", **kw}
    )


def _page(*paragraphs: str) -> tuple[str, bytes]:
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    return "text/html", f"<html><body>{body}</body></html>".encode()


async def _node(state, deps, store=None):  # type: ignore[no-untyped-def]
    store = store or InMemoryRunStore()
    delta = await run_researcher(state, deps, store)
    return state.model_copy(update=delta), store


# --------------------------------------------------------------------------- budget


async def test_or04_fr05_tool_budget_never_exceeded_and_verifies_partial(make_state) -> None:
    search, fetcher = FakeSearch(), FakeFetcher()
    deps = deps_with(search, fetcher)
    plan = plan_of(subtask("t1", "a one"), subtask("t2", "b two"), subtask("t3", "c three"))
    state = researching(make_state, plan, limits=RunLimits(max_tool_calls=5, max_parallel=1))
    final, store = await _node(state, deps)

    assert len(search.calls) + len(fetcher.calls) == 5
    assert final.usage.tool_calls == 5
    # OR-04: evidence was collected, so it is verified (no tools needed) and a partial report
    # is written from it.
    assert final.status == RunStatus.VERIFYING
    assert final.partial_reason == "tool call limit reached (5)"
    [payload] = [p for _, t, p in store.events if t == "tool_budget_exhausted"]
    assert payload["limit"] == "tool_budget" and payload["tool_calls_this_node"] == 5
    # t1 finished (4 calls) and its evidence is kept; t2 got 1 call; t3 never started.
    assert final.task_status == {
        "t1": TaskStatus.DONE,
        "t2": TaskStatus.DONE,
        "t3": TaskStatus.PENDING,
    }
    results = await deps.evidence.load_task_results(state.run_id)
    assert set(results["t1"].evidence_ids) <= set(final.evidence_ids)
    assert results["t1"].evidence_ids
    assert "stopped early" in (results["t2"].note or "")
    assert "t3" not in results


async def test_or04_budget_counts_usage_already_spent(make_state) -> None:
    search, fetcher = FakeSearch(), FakeFetcher()
    plan = plan_of(subtask("t1", "a one"), subtask("t2", "b two"))
    state = researching(
        make_state,
        plan,
        limits=RunLimits(max_tool_calls=10, max_parallel=3),
        usage=Usage(tool_calls=7),
    )
    final, _ = await _node(state, deps_with(search, fetcher))
    assert len(search.calls) + len(fetcher.calls) == 3
    assert final.usage.tool_calls == 10
    assert final.evidence_ids
    assert (
        final.status == RunStatus.VERIFYING
    )  # tool limit with evidence → verify, then partial report (OR-04)
    assert final.partial_reason == "tool call limit reached (10)"


async def test_or04_time_limit_stops_tool_calls(make_state) -> None:
    started = datetime(2026, 12, 1, tzinfo=UTC)
    now = [started + timedelta(seconds=10)]
    search, fetcher = FakeSearch(), FakeFetcher()

    class AdvancingSearch(FakeSearch):
        async def search(self, query, *, max_results, trace_id):  # type: ignore[no-untyped-def]
            now[0] = started + timedelta(seconds=1000)  # time passes during the search
            return await search.search(query, max_results=max_results, trace_id=trace_id)

    deps = deps_with(AdvancingSearch(), fetcher, clock=lambda: now[0])
    state = researching(
        make_state,
        plan_of(subtask("t1", "a one")),
        limits=RunLimits(max_seconds=300),
        started_at=started,
    )
    final, _ = await _node(state, deps)
    assert len(search.calls) == 1 and fetcher.calls == []
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "time limit reached (300s)"


# --------------------------------------------------------------------------- cancel


async def test_fr05_t12_cancel_mid_research_stops_new_calls_and_keeps_evidence(
    make_state,
) -> None:
    tracker = Tracker()
    store = LoggingRunStore(tracker)
    search, fetcher = FakeSearch(), FakeFetcher()
    calls_at_cancel: list[int] = []

    def on_emit(run_id, event_type, payload):  # type: ignore[no-untyped-def]
        if event_type == "task_completed" and not calls_at_cancel:
            store.cancel.add(run_id)
            calls_at_cancel.append(len(search.calls) + len(fetcher.calls))

    store.on_emit = on_emit
    plan = plan_of(*(subtask(f"t{i}", f"query {i}") for i in range(1, 6)))
    state = researching(make_state, plan, limits=RunLimits(max_parallel=2))
    deps = deps_with(search, fetcher)
    final, _ = await _node(state, deps, store)

    assert final.status == RunStatus.CANCELLED
    assert len(search.calls) + len(fetcher.calls) == calls_at_cancel[0]
    results = await deps.evidence.load_task_results(state.run_id)
    first_done = next(r for r in results.values() if r.status == "DONE" and r.evidence_ids)
    assert set(first_done.evidence_ids) <= set(final.evidence_ids)
    assert set(final.evidence_ids) == set(deps.evidence.evidence)  # nothing stored is dropped
    assert TaskStatus.PENDING in final.task_status.values()
    assert "run_cancelled" in store.event_types(state.run_id)


async def test_fr05_cancel_before_any_task_leaves_all_pending(make_state) -> None:
    store = InMemoryRunStore()
    search = FakeSearch()
    state = researching(make_state, plan_of(subtask("t1", "x one"), subtask("t2", "y two")))
    store.cancel.add(state.run_id)
    final, _ = await _node(state, deps_with(search), store)
    assert search.calls == []
    assert final.status == RunStatus.CANCELLED
    assert set(final.task_status.values()) == {TaskStatus.PENDING}


async def test_lease_lost_propagates(make_state) -> None:
    store = InMemoryRunStore()
    state = researching(make_state, plan_of(subtask("t1", "x one"), subtask("t2", "y two")))
    store.lost.add(state.run_id)
    with pytest.raises(LeaseLost):
        await run_researcher(state, deps_with(), store)


async def test_lease_lost_in_evidence_store_propagates(make_state) -> None:
    evidence = InMemoryEvidenceStore()
    state = researching(make_state, plan_of(subtask("t1", "x one"), subtask("t2", "y two")))
    evidence.lost.add(state.run_id)
    with pytest.raises(LeaseLost):
        await run_researcher(state, deps_with(evidence=evidence), InMemoryRunStore())


# --------------------------------------------------------------------------- resume


async def test_or02_resume_skips_tasks_with_saved_results(make_state) -> None:
    evidence = InMemoryEvidenceStore()
    plan = plan_of(subtask("t1", "q one"), subtask("t2", "q two"), subtask("t3", "q three"))
    state = researching(make_state, plan, usage=Usage(tool_calls=1))
    saved_ev = [uuid.uuid4(), uuid.uuid4()]
    saved_src = [uuid.uuid4()]
    await evidence.save_task_result(
        state.run_id,
        TaskResearchResult(
            task_key="t1",
            status="DONE",
            queries=["q one"],
            source_ids=saved_src,
            evidence_ids=saved_ev,
            usage=Usage(tool_calls=4),
        ),
    )
    await evidence.save_task_result(
        state.run_id,
        TaskResearchResult(task_key="t2", status="FAILED", usage=Usage(tool_calls=1)),
    )
    search = FakeSearch()
    final, _ = await _node(state, deps_with(search, evidence=evidence))

    assert [q for q, _ in search.calls] == ["q three"]
    assert final.task_status["t1"] == TaskStatus.DONE
    assert final.task_status["t2"] == TaskStatus.FAILED
    assert final.task_status["t3"] == TaskStatus.DONE
    assert final.evidence_ids[:2] == saved_ev  # plan order
    assert final.source_ids[0] == saved_src[0]
    # Usage of results saved before the crash is counted once (it was never committed).
    assert final.usage.tool_calls == 1 + 4 + 1 + 4


async def test_or02_committed_tasks_not_double_counted(make_state) -> None:
    evidence = InMemoryEvidenceStore()
    plan = plan_of(subtask("t1", "q one"), subtask("t2", "q two"))
    ev = uuid.uuid4()
    state = researching(make_state, plan, usage=Usage(tool_calls=4), evidence_ids=[ev])
    state = state.model_copy(
        update={"task_status": {"t1": TaskStatus.DONE, "t2": TaskStatus.PENDING}}
    )
    await evidence.save_task_result(
        state.run_id,
        TaskResearchResult(
            task_key="t1", status="DONE", evidence_ids=[ev], usage=Usage(tool_calls=4)
        ),
    )
    search = FakeSearch()
    final, _ = await _node(state, deps_with(search, evidence=evidence))
    assert [q for q, _ in search.calls] == ["q two"]
    assert final.usage.tool_calls == 4 + 4
    assert final.evidence_ids.count(ev) == 1


# ------------------------------------------------------------- fetch failure handling


async def test_ev01_fetch_failure_keeps_snippet_only_source(make_state) -> None:
    url = "https://example.test/a"
    search = FakeSearch({"q": [hit(url, "q", snippet="Snippet: value is 42 units.")]})
    fetcher = FakeFetcher({url: ToolTransient("timeout", "read timed out")})
    deps = deps_with(search, fetcher)
    state = researching(make_state, plan_of(subtask("t1", "q")))
    final, _ = await _node(state, deps)

    [src] = deps.evidence.sources.values()
    assert src.status == SourceStatus.SNIPPET_ONLY
    assert src.extraction_method == ExtractionMethod.SNIPPET
    assert src.error_code == "timeout"
    [ev] = deps.evidence.evidence.values()
    assert ev.locator == "snippet" and ev.passage == "Snippet: value is 42 units."
    assert final.evidence_ids == [ev.id]
    assert final.status == RunStatus.VERIFYING
    res = (await deps.evidence.load_task_results(state.run_id))["t1"]
    assert res.status == "DONE" and res.note == "only snippets found"
    assert any(e.code == "timeout" and e.retryable for e in final.errors)


@pytest.mark.parametrize(
    "exc",
    [
        ToolPermanent("http_404", "not found"),
        ExtractionFailed("pdf_broken", "no text layer"),
    ],
)
async def test_ev01_fetch_failure_without_snippet_is_unreachable(make_state, exc) -> None:
    url = "https://example.test/a"
    deps = deps_with(FakeSearch({"q": [hit(url, "q")]}), FakeFetcher({url: exc}))
    final, _ = await _node(researching(make_state, plan_of(subtask("t1", "q"))), deps)
    [src] = deps.evidence.sources.values()
    assert src.status == SourceStatus.UNREACHABLE and src.error_code == exc.code
    assert deps.evidence.evidence == {}
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == NO_EVIDENCE_REASON


async def test_sec01_blocked_source_stored_without_evidence(make_state) -> None:
    url = "http://169.254.169.254/latest/meta-data"
    deps = deps_with(
        FakeSearch({"q": [hit(url, "q", snippet="metadata snippet")]}),
        FakeFetcher({url: ToolBlocked("ssrf_blocked", "link-local address")}),
    )
    final, _ = await _node(researching(make_state, plan_of(subtask("t1", "q"))), deps)
    [src] = deps.evidence.sources.values()
    assert src.status == SourceStatus.BLOCKED and src.error_code == "ssrf_blocked"
    assert deps.evidence.evidence == {}  # even the snippet is not used
    assert final.evidence_ids == []
    assert final.source_ids == [src.id]


async def test_all_searches_failing_marks_task_failed(make_state) -> None:
    search = FakeSearch(
        {
            "q1": ToolTransient("http_503", "unavailable"),
            "q2": ToolPermanent("http_401", "bad key"),
        }
    )
    deps = deps_with(search)
    final, _ = await _node(researching(make_state, plan_of(subtask("t1", "q1", "q2"))), deps)
    assert final.task_status["t1"] == TaskStatus.FAILED
    assert [e.code for e in final.errors] == ["http_503", "http_401"]
    assert all(e.node == "researcher" for e in final.errors)
    assert final.status == RunStatus.PARTIAL


async def test_one_failed_query_does_not_fail_task(make_state) -> None:
    search = FakeSearch({"q1": ToolTransient("http_503", "unavailable")})
    deps = deps_with(search)
    final, _ = await _node(researching(make_state, plan_of(subtask("t1", "q1", "q2"))), deps)
    assert final.task_status["t1"] == TaskStatus.DONE
    assert final.evidence_ids
    assert final.status == RunStatus.VERIFYING


async def test_no_hits_gives_no_sources_note(make_state) -> None:
    deps = deps_with(FakeSearch({"q": []}))
    final, _ = await _node(researching(make_state, plan_of(subtask("t1", "q"))), deps)
    res = (await deps.evidence.load_task_results(final.run_id))["t1"]
    assert res.status == "DONE" and res.note == "no sources"
    assert final.partial_reason == NO_EVIDENCE_REASON


async def test_crash_in_one_task_does_not_cancel_siblings(make_state) -> None:
    class Boom(FakeSearch):
        async def search(self, query, *, max_results, trace_id):  # type: ignore[no-untyped-def]
            if query == "bad":
                raise RuntimeError("adapter bug")
            return await super().search(query, max_results=max_results, trace_id=trace_id)

    deps = deps_with(Boom())
    plan = plan_of(subtask("t1", "bad"), subtask("t2", "good"))
    final, _ = await _node(researching(make_state, plan), deps)
    assert final.task_status == {"t1": TaskStatus.FAILED, "t2": TaskStatus.DONE}
    assert any(e.code == "internal_error" for e in final.errors)
    assert final.status == RunStatus.VERIFYING


async def test_extractor_bug_degrades_to_snippet(make_state) -> None:
    def broken(_result):  # type: ignore[no-untyped-def]
        raise ValueError("parser bug")

    url = "https://example.test/a"
    deps = deps_with(
        FakeSearch({"q": [hit(url, "q", snippet="snippet text")]}),
        FakeFetcher({url: _page("some text")}),
    )
    deps = dataclasses.replace(deps, extractor=broken)
    final, _ = await _node(researching(make_state, plan_of(subtask("t1", "q"))), deps)
    [src] = deps.evidence.sources.values()
    assert src.status == SourceStatus.SNIPPET_ONLY and src.error_code == "internal_error"
    assert final.task_status["t1"] == TaskStatus.DONE


async def test_no_plan_fails(make_state) -> None:
    state = make_state(status=RunStatus.RESEARCHING)
    final, _ = await _node(state, deps_with())
    assert final.status == RunStatus.FAILED
    assert final.errors[-1].code == "no_plan"


# --------------------------------------------------------------- per-task behaviour


async def test_fetched_source_has_quality_and_relevant_passages_only(make_state) -> None:
    url = "https://docs.vendor.test/docs/sensor"
    page = _page(
        "The sensor measurements show 42 mA at 3.3 V under load.",
        "Unrelated paragraph about the weather, which should score low for relevance.",
    )
    deps = deps_with(
        FakeSearch({"sensor current": [hit(url, "sensor current")]}), FakeFetcher({url: page})
    )
    state = researching(
        make_state, plan_of(subtask("t1", "sensor current")), source_preferences=["vendor.test"]
    )
    final, _ = await _node(state, deps)
    [src] = deps.evidence.sources.values()
    assert src.status == SourceStatus.FETCHED
    assert src.kind == SourceKind.PRIMARY
    assert "/docs" in src.trust_reason and "matches user source preference" in src.trust_reason
    assert src.date_reason.startswith("unknown")
    passages = [e.passage for e in deps.evidence.evidence.values()]
    assert passages == ["The sensor measurements show 42 mA at 3.3 V under load."]
    assert final.evidence_ids


async def test_research_task_trace_ids_unique_per_tool_call(make_state) -> None:
    search, fetcher = FakeSearch(), FakeFetcher()
    deps = deps_with(search, fetcher)
    state = researching(make_state, plan_of(subtask("t1", "q a", "q b")))
    guard = ToolGuard.from_state(state, InMemoryRunStore())
    ctx = ResearchContext(run_id=state.run_id, deps=deps, guard=guard)
    result = await research_task(state.plan.subtasks[0], ctx)
    trace_ids = [t for _, t in search.calls] + [t for _, t in fetcher.calls]
    assert len(trace_ids) == len(set(trace_ids)) == result.usage.tool_calls == 5
    assert result.status == "ok" and result.output is not None
    assert result.output.queries == ["q a", "q b"]
    assert result.evidence_ids == result.output.evidence_ids


def test_rank_hits_merges_duplicates_and_prefers_user_domains() -> None:
    hits = [
        hit("https://a.test/x?utm_source=1", "q1", rank=2, score=0.5),
        hit("https://b.test/y", "q1", rank=1, score=0.9),
        hit("https://a.test/x", "q2", rank=1, score=0.7, snippet="later snippet"),
        hit("https://pref.example.org/z", "q2", rank=3),
    ]
    ranked = rank_hits(hits, ["example.org"], 3)
    # Preferred domain first; then rank 1 hits by provider score; duplicates merged.
    assert [h.url for h in ranked] == [
        "https://pref.example.org/z",
        "https://b.test/y",
        "https://a.test/x",
    ]
    assert ranked[2].snippet == "later snippet"
    assert len(rank_hits(hits, [], 2)) == 2
