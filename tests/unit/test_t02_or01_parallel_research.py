"""T-02 / OR-01: bounded parallel research and loss-free merge by task id."""

from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.research_node import run_researcher
from app.schemas.common import RunStatus, TaskStatus
from app.schemas.runs import RunLimits
from app.schemas.state import RunState
from app.tools.fake import FakeFetcher, FakeSearch
from tests.unit._research_fakes import (
    LoggingRunStore,
    SlowFetcher,
    SlowSearch,
    Tracker,
    deps_with,
    plan_of,
    researching,
    subtask,
)


def _six_task_plan():  # type: ignore[no-untyped-def]
    return plan_of(
        subtask("t1", "alpha sensor"),
        subtask("t2", "beta sensor"),
        subtask("t3", "gamma sensor"),
        subtask("t4", "delta sensor"),
        subtask("t5", "epsilon sensor"),
        subtask("t6", "zeta sensor", depends_on=("t1", "t2")),
    )


async def _run(make_state, limits: RunLimits, delay: float = 0.02):  # type: ignore[no-untyped-def]
    tracker = Tracker()
    store = LoggingRunStore(tracker)
    evidence = InMemoryEvidenceStore()
    deps = deps_with(
        search=SlowSearch(FakeSearch(), tracker, delay),
        fetcher=SlowFetcher(FakeFetcher(), tracker, delay),
        evidence=evidence,
    )
    state: RunState = researching(make_state, _six_task_plan(), limits=limits)
    delta = await run_researcher(state, deps, store)
    return state.model_copy(update=delta), tracker, store, evidence


async def test_t02_or01_parallel_research_bounded_by_max_parallel(make_state) -> None:
    final, tracker, _, _ = await _run(make_state, RunLimits(max_parallel=3, max_tool_calls=100))
    assert 1 < tracker.max_in_flight <= 3
    assert final.status == RunStatus.VERIFYING
    assert set(final.task_status.values()) == {TaskStatus.DONE}


async def test_t02_or01_serial_when_max_parallel_is_one(make_state) -> None:
    _, tracker, _, _ = await _run(make_state, RunLimits(max_parallel=1, max_tool_calls=100))
    assert tracker.max_in_flight == 1


async def test_t02_or01_merge_keeps_every_task_result(make_state) -> None:
    final, _, _, evidence = await _run(make_state, RunLimits(max_parallel=3, max_tool_calls=100))
    results = await evidence.load_task_results(final.run_id)
    assert set(results) == {"t1", "t2", "t3", "t4", "t5", "t6"}
    merged = set(final.evidence_ids)
    for res in results.values():
        assert res.status == "DONE"
        assert res.evidence_ids, res.task_key
        assert set(res.evidence_ids) <= merged
        assert set(res.source_ids) <= set(final.source_ids)
    # No duplicates and nothing outside the store.
    assert len(final.evidence_ids) == len(merged)
    assert merged == set(evidence.evidence)
    # Merge order follows the plan, not completion order.
    expected = list(dict.fromkeys(i for t in ("t1", "t2", "t3", "t4", "t5", "t6")
                                  for i in results[t].evidence_ids))  # fmt: skip
    assert final.evidence_ids == expected
    assert final.usage.tool_calls == sum(r.usage.tool_calls for r in results.values())


async def test_t02_or01_depends_on_waits_for_dependencies(make_state) -> None:
    _, tracker, _, _ = await _run(make_state, RunLimits(max_parallel=3, max_tool_calls=100))
    log = tracker.log
    t6_first_search = log.index(("search", "zeta sensor"))
    assert log.index(("task_completed", "t1")) < t6_first_search
    assert log.index(("task_completed", "t2")) < t6_first_search


async def test_t02_or01_task_events_emitted(make_state) -> None:
    final, _, store, _ = await _run(make_state, RunLimits(max_parallel=3, max_tool_calls=100))
    completed = [p for _, t, p in store.events if t == "task_completed"]
    assert sorted(p["task_id"] for p in completed) == ["t1", "t2", "t3", "t4", "t5", "t6"]
    assert all(p["status"] == "DONE" and p["evidence"] > 0 for p in completed)
    assert set(completed[0]) == {"task_id", "round", "status", "sources", "evidence", "note"}
    assert all(p["round"] == 0 for p in completed)
    assert store.event_types(final.run_id).count("task_started") == 6
