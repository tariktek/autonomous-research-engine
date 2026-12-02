from datetime import UTC, datetime, timedelta

import pytest

from app.graph.builder import GraphDeps, run_graph
from app.graph.store import InMemoryRunStore, LeaseLost
from app.graph.supervisor import END, route
from app.llm.base import LLMRefusal
from app.llm.fake import FakeProvider
from app.schemas.common import RunStatus, TaskStatus, Usage
from app.schemas.runs import RunLimits


def _deps(llm: FakeProvider, store: InMemoryRunStore) -> GraphDeps:
    return GraphDeps(llm=llm, store=store, validation_retries=2)


@pytest.mark.parametrize(
    "status,node",
    [
        (RunStatus.PLANNING, "planner"),
        (RunStatus.RESEARCHING, "researcher"),
        (RunStatus.VERIFYING, "verifier"),
        (RunStatus.WRITING, "writer"),
        (RunStatus.COMPLETED, END),
        (RunStatus.CANCELLED, END),
    ],
)
def test_supervisor_routes_by_status(make_state, status: RunStatus, node: str) -> None:
    assert route(make_state(status=status)) == node


async def test_full_run_walks_state_machine_and_checkpoints_each_node(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    state = make_state()
    final = await run_graph(_deps(llm, store), state)

    # Sprint 1: research is stubbed, so no evidence → PARTIAL (never a fake COMPLETED).
    assert final.status == RunStatus.PARTIAL
    assert final.plan is not None and len(final.plan.subtasks) == 3
    assert set(final.task_status.values()) == {TaskStatus.SKIPPED}
    assert [node for _, node, _, _ in store.checkpoints] == [
        "planner",
        "researcher",
        "verifier",
        "writer",
    ]
    assert [v for *_, v in store.checkpoints] == [1, 2, 3, 4]
    types = store.event_types(state.run_id)
    assert types[0] == "node_started" and types[-1] == "run_finished"
    assert final.usage.llm_calls == 1


async def test_fr05_cancel_before_node_stops_without_new_calls(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    state = make_state()
    store.cancel.add(state.run_id)
    final = await run_graph(_deps(llm, store), state)
    assert final.status == RunStatus.CANCELLED
    assert llm.calls == []
    assert "run_cancelled" in store.event_types(state.run_id)


async def test_or04_time_limit_ends_run_as_partial(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    started = datetime.now(UTC) - timedelta(seconds=400)
    final = await run_graph(_deps(llm, store), make_state(started_at=started))
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason is not None and "time limit" in final.partial_reason
    assert llm.calls == []


async def test_or04_cost_limit_ends_run_as_partial(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    state = make_state(
        status=RunStatus.RESEARCHING,
        limits=RunLimits(max_cost_usd="0.5"),  # type: ignore[arg-type]
        usage=Usage(cost_usd="0.6"),  # type: ignore[arg-type]
    )
    final = await run_graph(_deps(llm, store), state)
    assert final.status == RunStatus.PARTIAL
    assert "cost limit" in (final.partial_reason or "")


async def test_or02_resume_does_not_rerun_completed_planner(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    first = await run_graph(_deps(llm, store), make_state())
    assert first.plan is not None

    # Pretend the worker died right after the planner checkpoint, then resume from it.
    planner_state = store.checkpoints[0][2]
    assert planner_state.status == RunStatus.RESEARCHING
    llm2, store2 = FakeProvider(), InMemoryRunStore()
    resumed = await run_graph(_deps(llm2, store2), planner_state)
    assert llm2.calls_for("planner") == 0
    assert resumed.plan == first.plan
    assert resumed.status == RunStatus.PARTIAL


async def test_planner_failure_marks_run_failed(make_state) -> None:
    llm = FakeProvider({"planner": [LLMRefusal("refusal", "declined")]})
    store = InMemoryRunStore()
    final = await run_graph(_deps(llm, store), make_state())
    assert final.status == RunStatus.FAILED
    assert final.errors[0].node == "planner"


async def test_lease_lost_stops_without_commit(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    state = make_state()
    store.lost.add(state.run_id)
    with pytest.raises(LeaseLost):
        await run_graph(_deps(llm, store), state)
    assert store.checkpoints == []
