"""Follow-up research rounds (VERIFYING → RESEARCHING, OR-02 resume per round, OR-04 limits)."""

from typing import Any

from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.research_node import round_tasks, run_researcher
from app.graph.store import InMemoryRunStore
from app.schemas.common import RunStatus, TaskStatus, Usage
from app.schemas.evidence import TaskResearchResult
from app.schemas.runs import RunLimits
from app.tools.fake import FakeFetcher, FakeSearch
from tests.unit._research_fakes import deps_with, plan_of, researching, subtask

PLAN = plan_of(
    subtask("t1", "plan one"),
    subtask("t2", "plan two"),
    subtask("t3", "plan three", depends_on=("t1", "t2")),
)


async def _round0(make_state: Any) -> tuple[Any, InMemoryEvidenceStore]:
    evidence = InMemoryEvidenceStore()
    state = researching(make_state, PLAN)
    delta = await run_researcher(state, deps_with(evidence=evidence), InMemoryRunStore())
    return state.model_copy(update=delta), evidence


def _round1(state: Any, targets: dict[str, list[str]], **kw: Any) -> Any:
    return state.model_copy(
        update={"status": RunStatus.RESEARCHING, "round": 1, "research_targets": targets, **kw}
    )


async def test_round1_researches_only_targets_with_followup_queries(make_state) -> None:
    after0, evidence = await _round0(make_state)
    assert after0.status == RunStatus.VERIFYING
    round0 = dict(evidence.task_results)
    state = _round1(after0, {"t2": ["follow up two", "  ", "follow up two"], "t9": ["x"]})

    search, fetcher = FakeSearch(), FakeFetcher()
    store = InMemoryRunStore()
    delta = await run_researcher(state, deps_with(search, fetcher, evidence=evidence), store)
    final = state.model_copy(update=delta)

    assert [q for q, _ in search.calls] == ["follow up two"]  # only t2, deduped queries
    assert final.status == RunStatus.VERIFYING
    assert final.research_targets == state.research_targets  # kept for the verifier
    # Round-0 results are untouched; the new result is stored under round 1.
    assert {k: v for k, v in evidence.task_results.items() if k[2] == 0} == round0
    r1 = await evidence.load_task_results(state.run_id, round=1)
    assert set(r1) == {"t2"} and r1["t2"].round == 1 and r1["t2"].queries == ["follow up two"]
    # New ids are appended to the earlier ones; usage grows by this round's tool calls.
    assert final.evidence_ids[: len(after0.evidence_ids)] == after0.evidence_ids
    assert set(r1["t2"].evidence_ids) <= set(final.evidence_ids)
    assert len(final.evidence_ids) > len(after0.evidence_ids)
    assert final.usage.tool_calls == after0.usage.tool_calls + r1["t2"].usage.tool_calls
    assert final.task_status == after0.task_status
    completed = [p for _, t, p in store.events if t == "task_completed"]
    assert [(p["task_id"], p["round"]) for p in completed] == [("t2", 1)]


async def test_round1_empty_query_list_uses_plan_queries(make_state) -> None:
    state = researching(make_state, PLAN, round=1, research_targets={"t3": []})
    [task] = round_tasks(state, PLAN)
    assert task.search_queries == ["plan three"]
    assert task.depends_on == []  # dependencies outside the targets are already done
    both = researching(make_state, PLAN, round=1, research_targets={"t1": ["a"], "t3": ["b"]})
    assert [t.depends_on for t in round_tasks(both, PLAN)] == [[], ["t1"]]
    many = researching(make_state, PLAN, round=1, research_targets={"t1": ["a", "b", "c", "d"]})
    assert round_tasks(many, PLAN)[0].search_queries == ["a", "b", "c"]


async def test_or02_resume_within_round1_skips_finished_targets(make_state) -> None:
    after0, evidence = await _round0(make_state)
    state = _round1(after0, {"t1": ["again one"], "t2": ["again two"]})
    # A crash after t1 of round 1 was saved, before the node committed.
    saved = TaskResearchResult(
        task_key="t1", round=1, status="DONE", queries=["again one"], usage=Usage(tool_calls=4)
    )
    await evidence.save_task_result(state.run_id, saved)

    search = FakeSearch()
    delta = await run_researcher(state, deps_with(search, evidence=evidence), InMemoryRunStore())
    final = state.model_copy(update=delta)
    assert [q for q, _ in search.calls] == ["again two"]
    r1 = await evidence.load_task_results(state.run_id, round=1)
    assert set(r1) == {"t1", "t2"}
    # The saved-but-uncommitted result's usage is merged exactly once.
    assert final.usage.tool_calls == (after0.usage.tool_calls + 4 + r1["t2"].usage.tool_calls)
    assert final.status == RunStatus.VERIFYING


async def test_round1_without_new_evidence_still_goes_to_verifying(make_state) -> None:
    after0, evidence = await _round0(make_state)
    state = _round1(after0, {"t1": ["nothing here"]})
    search = FakeSearch({"nothing here": []})
    delta = await run_researcher(state, deps_with(search, evidence=evidence), InMemoryRunStore())
    final = state.model_copy(update=delta)
    assert final.status == RunStatus.VERIFYING and final.partial_reason is None
    assert final.evidence_ids == after0.evidence_ids


async def test_round1_failed_followup_keeps_task_done(make_state) -> None:
    from app.tools.ports import ToolTransient

    after0, evidence = await _round0(make_state)
    state = _round1(after0, {"t1": ["broken"]})
    search = FakeSearch({"broken": ToolTransient("http_503", "unavailable")})
    delta = await run_researcher(state, deps_with(search, evidence=evidence), InMemoryRunStore())
    final = state.model_copy(update=delta)
    assert final.task_status["t1"] == TaskStatus.DONE
    assert [e.code for e in final.errors][-1] == "http_503"
    assert final.status == RunStatus.VERIFYING


async def test_or04_round1_tool_limit_with_evidence_routes_to_verifying(make_state) -> None:
    after0, evidence = await _round0(make_state)
    limits = RunLimits(max_tool_calls=after0.usage.tool_calls + 1)
    state = _round1(after0, {"t1": ["more one"], "t2": ["more two"]}, limits=limits)
    search, fetcher = FakeSearch(), FakeFetcher()
    delta = await run_researcher(
        state, deps_with(search, fetcher, evidence=evidence), InMemoryRunStore()
    )
    final = state.model_copy(update=delta)
    assert len(search.calls) + len(fetcher.calls) == 1
    assert final.status == RunStatus.VERIFYING
    assert final.partial_reason == f"tool call limit reached ({limits.max_tool_calls})"
