"""Writer node + Supervisor routing: COMPLETED path, partial reports on limits (OR-04, FR-05,
T-05), cancel (FR-05, UI-05, T-12)."""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from app.graph.builder import run_graph
from app.graph.store import InMemoryRunStore
from app.graph.supervisor import BudgetAction, budget_action, budget_stop_reason
from app.llm.base import LLMResult
from app.llm.fake import FakeProvider
from app.schemas.common import RunStatus, Usage
from app.schemas.runs import RunLimits
from app.tools.fake import FakeFetcher, FakeSearch
from tests.unit._report_fakes import World, standard_world
from tests.unit._research_fakes import deps_with


def _nodes(store: InMemoryRunStore) -> list[str]:
    return [node for _, node, _, _ in store.checkpoints]


async def test_fr04_completed_with_fake_writer(make_state) -> None:
    w = await standard_world(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    state = w.state(make_state, usage=Usage(input_tokens=100, llm_calls=1))
    final = await run_graph(w.deps(llm, store), state)

    assert final.status == RunStatus.COMPLETED and final.partial_reason is None
    assert llm.calls_for("writer") == 1
    assert final.usage.llm_calls == 2 and final.usage.input_tokens > 100
    report = await w.claims.latest_report(w.run_id)
    assert report is not None and final.report_id == report.id and report.version == 1
    assert report.doc.mode == "llm" and report.doc.complete
    assert len(report.doc.findings) == 2 and len(report.doc.conflicts) == 1
    assert report.doc.stats.usage == final.usage
    [(_, _, payload)] = [e for e in store.events if e[1] == "report_ready"]
    assert payload == {"report_id": str(report.id), "version": 1, "mode": "llm"}
    assert _nodes(store) == ["writer"]
    assert store.checkpoints[-1][2].report_id == report.id


async def test_writer_without_claims_gives_deterministic_partial(make_state) -> None:
    w = World(uuid.uuid4())
    await w.source("a", "https://a.test/")
    llm = FakeProvider()
    final = await run_graph(w.deps(llm), w.state(make_state))
    assert llm.calls == []  # nothing to cite: the model is not called
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "no supported findings"
    report = await w.claims.latest_report(w.run_id)
    assert report is not None and report.doc.mode == "deterministic"


async def test_earlier_partial_reason_wins_even_with_llm_report(make_state) -> None:
    w = await standard_world(uuid.uuid4())
    state = w.state(make_state, partial_reason="tool call limit reached (30)")
    final = await run_graph(w.deps(FakeProvider()), state)
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "tool call limit reached (30)"
    report = await w.claims.latest_report(w.run_id)
    assert report is not None and report.doc.mode == "llm" and not report.doc.complete


# ------------------------------------------------------------------ OR-04 limits


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"usage": Usage(input_tokens=40_000)}, "token limit reached (40000)"),
        ({"usage": Usage(cost_usd=Decimal("1.5"))}, "cost limit reached (1.0 USD)"),
        (
            {"started_at": datetime.now(UTC) - timedelta(seconds=400)},
            "time limit reached (300s)",
        ),
    ],
)
async def test_t05_or04_limit_before_writing_gives_deterministic_report(
    make_state, overrides: dict[str, Any], reason: str
) -> None:
    w = await standard_world(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    final = await run_graph(w.deps(llm, store), w.state(make_state, **overrides))

    assert llm.calls == []
    assert final.status == RunStatus.PARTIAL and final.partial_reason == reason
    report = await w.claims.latest_report(w.run_id)
    assert report is not None and final.report_id == report.id
    assert report.doc.mode == "deterministic" and report.doc.partial_reason == reason
    assert len(report.doc.findings) == 2  # collected, verified evidence is not lost
    types = store.event_types(w.run_id)
    assert (
        types.index("budget_exhausted") < types.index("report_ready") < types.index("run_finished")
    )


async def test_t05_or04_writer_reservation_refused_no_llm_call(make_state) -> None:
    # Under the limit, so the guard lets the writer run, but the reservation for the worst
    # case (prompt + writer_max_output_tokens) does not fit: no model call.
    w = await standard_world(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    state = w.state(make_state, usage=Usage(input_tokens=38_000))
    final = await run_graph(w.deps(llm, store), state)
    assert llm.calls == []
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "token limit reached (40000)"
    assert any(e.code == "budget_exhausted" for e in final.errors)
    report = await w.claims.latest_report(w.run_id)
    assert report is not None and report.doc.mode == "deterministic"


@pytest.mark.parametrize(
    "status,node", [(RunStatus.RESEARCHING, "researcher"), (RunStatus.VERIFYING, "verifier")]
)
async def test_t05_or04_limit_during_research_or_verify_routes_to_partial_report(
    make_state, status: RunStatus, node: str
) -> None:
    w = await standard_world(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    search, fetcher = FakeSearch(), FakeFetcher()
    deps = w.deps(llm, store, research=deps_with(search, fetcher, evidence=w.evidence))
    started = datetime.now(UTC) - timedelta(seconds=400)
    final = await run_graph(deps, w.state(make_state, status=status, started_at=started))

    assert llm.calls == [] and search.calls == [] and fetcher.calls == []
    assert _nodes(store) == [node, "writer"]
    after_guard = store.checkpoints[0][2]
    assert after_guard.status == RunStatus.WRITING
    assert after_guard.partial_reason == "time limit reached (300s)"
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "time limit reached (300s)"
    report = await w.claims.latest_report(w.run_id)
    assert report is not None and report.doc.mode == "deterministic"


async def test_t05_or04_limit_at_planner_ends_partial_without_report(make_state) -> None:
    w = World(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    state = make_state(run_id=w.run_id, usage=Usage(cost_usd=Decimal("2")))
    final = await run_graph(w.deps(llm, store), state)
    assert final.status == RunStatus.PARTIAL and "cost limit" in (final.partial_reason or "")
    assert llm.calls == [] and w.claims.reports == []


async def test_t05_or04_tool_limit_in_research_writes_partial_report(make_state) -> None:
    """The tool limit stops research (with evidence → VERIFYING); it blocks neither the verifier
    nor the writer, which make no tool calls, and no further research round is scheduled."""
    w = World(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    search, fetcher = FakeSearch(), FakeFetcher()
    deps = w.deps(llm, store, research=deps_with(search, fetcher, evidence=w.evidence))
    state = w.state(
        make_state,
        status=RunStatus.RESEARCHING,
        limits=RunLimits(max_tool_calls=3, max_parallel=1),
        task_status={"t1": "PENDING", "t2": "PENDING"},
    )
    final = await run_graph(deps, state)
    assert len(search.calls) + len(fetcher.calls) == 3
    assert _nodes(store) == ["researcher", "verifier", "writer"]
    assert final.evidence_ids
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "tool call limit reached (3)"
    assert w.claims.reports  # partial report from the collected evidence


def test_or04_tool_limit_only_stops_tool_nodes(make_state) -> None:
    state = make_state(limits=RunLimits(max_tool_calls=5), usage=Usage(tool_calls=5))
    assert budget_stop_reason(state) == "tool call limit reached (5)"
    assert budget_stop_reason(state, node="researcher") == "tool call limit reached (5)"
    assert budget_stop_reason(state, node="verifier") is None
    assert budget_stop_reason(state, node="writer") is None


def test_or04_budget_action_is_deterministic(make_state) -> None:
    with_ev = make_state(evidence_ids=[uuid.uuid4()])
    without = make_state()
    assert budget_action("planner", with_ev) == BudgetAction.STOP
    assert budget_action("researcher", with_ev) == BudgetAction.WRITE_PARTIAL
    assert budget_action("verifier", with_ev) == BudgetAction.WRITE_PARTIAL
    assert budget_action("researcher", without) == BudgetAction.STOP
    assert budget_action("writer", without) == BudgetAction.WRITE_WITHOUT_LLM


# ------------------------------------------------------------------ FR-05 cancel


@pytest.mark.parametrize(
    "status",
    [RunStatus.PLANNING, RunStatus.RESEARCHING, RunStatus.VERIFYING, RunStatus.WRITING],
)
async def test_t12_fr05_cancel_at_any_node_stops_without_new_calls(
    make_state, status: RunStatus
) -> None:
    w = await standard_world(uuid.uuid4())
    llm, store = FakeProvider(), InMemoryRunStore()
    search, fetcher = FakeSearch(), FakeFetcher()
    deps = w.deps(llm, store, research=deps_with(search, fetcher, evidence=w.evidence))
    evidence_before = dict(w.evidence.evidence)
    store.cancel.add(w.run_id)
    final = await run_graph(deps, w.state(make_state, status=status))

    assert final.status == RunStatus.CANCELLED
    assert llm.calls == [] and search.calls == [] and fetcher.calls == []
    assert w.claims.reports == [] and final.report_id is None
    assert w.evidence.evidence == evidence_before  # evidence stays readable (UI-05)
    assert len(store.checkpoints) == 1 and store.checkpoints[0][2].status == RunStatus.CANCELLED
    assert store.event_types(w.run_id)[0] == "run_cancelled"


async def test_t12_fr05_cancel_during_writer_call_saves_no_report(make_state) -> None:
    w = await standard_world(uuid.uuid4())
    store = InMemoryRunStore()

    class CancellingLLM(FakeProvider):
        async def generate_structured(self, **kw: Any) -> LLMResult[Any]:
            result = await super().generate_structured(**kw)
            store.cancel.add(w.run_id)  # the user cancels while the model is writing
            return result

    llm = CancellingLLM()
    final = await run_graph(w.deps(llm, store), w.state(make_state))
    assert llm.calls_for("writer") == 1
    assert final.status == RunStatus.CANCELLED
    assert w.claims.reports == [] and final.report_id is None
    assert final.usage.llm_calls == 1  # spent tokens are still counted
    assert "run_cancelled" in store.event_types(w.run_id)
