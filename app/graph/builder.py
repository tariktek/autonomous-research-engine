"""LangGraph wiring (SRS §04).

Every node is wrapped by `_guarded`, which (1) checks lease and cancel, (2) applies the budget
guard (see `supervisor.budget_action`: a limit before the researcher/verifier routes to WRITING
for a partial report, before the writer runs it without the model), (3) runs the node, and
(4) commits state + checkpoint + events atomically. Routing after
every node goes through the Supervisor's `route`, so a resumed run re-enters at the node that
matches its last committed status and never re-runs a completed step (OR-02).
"""

import logging
from collections.abc import Hashable
from datetime import UTC, datetime
from typing import Any, Protocol

from langgraph.graph import START, StateGraph

from app.agents.planner import run_planner
from app.agents.researcher import ResearchDeps
from app.graph.deps import AnalysisConfig, GraphDeps
from app.graph.research_node import run_researcher
from app.graph.store import EventSpec, RunStorePort
from app.graph.supervisor import (
    END,
    NODE_FOR_STATUS,
    BudgetAction,
    budget_action,
    budget_stop_reason,
    route,
)
from app.graph.verify_node import run_verifier
from app.graph.write_node import run_writer
from app.schemas.common import RunStatus, TaskStatus
from app.schemas.state import RunState

log = logging.getLogger(__name__)

__all__ = ["AnalysisConfig", "GraphDeps", "ResearchDeps", "build_graph", "run_graph"]


class NodeFn(Protocol):
    async def __call__(self, state: RunState) -> dict[str, Any]: ...


def build_graph(deps: GraphDeps) -> Any:
    nodes: dict[str, NodeFn] = {
        "planner": _planner(deps),
        "researcher": _researcher(deps),
        "verifier": _verifier(deps),
        "writer": _writer(deps),
    }
    # What a node runs instead when a limit is reached before it (only the writer has one).
    without_llm: dict[str, NodeFn] = {"writer": _writer(deps, llm_allowed=False)}
    graph = StateGraph(RunState)
    for name, fn in nodes.items():
        graph.add_node(name, _guarded(name, fn, deps.store, without_llm=without_llm.get(name)))
    targets: dict[Hashable, str] = {END: END}
    targets.update({n: n for n in NODE_FOR_STATUS.values()})
    graph.add_conditional_edges(START, route, targets)
    for name in nodes:
        graph.add_conditional_edges(name, route, targets)
    return graph.compile()


async def run_graph(deps: GraphDeps, state: RunState) -> RunState:
    if state.started_at is None:
        state = state.model_copy(update={"started_at": datetime.now(UTC)})
    result = await build_graph(deps).ainvoke(state, {"recursion_limit": 50})
    return result if isinstance(result, RunState) else RunState.model_validate(result)


def _guarded(
    name: str, fn: NodeFn, store: RunStorePort, *, without_llm: NodeFn | None = None
) -> NodeFn:
    async def node(state: RunState) -> dict[str, Any]:
        delta: dict[str, Any]
        events: list[EventSpec]
        control = await store.check_control(state.run_id)  # raises LeaseLost
        if control.cancel_requested:
            # FR-05 / UI-05: stop at once; stored evidence and checkpoints stay readable.
            delta = {"status": RunStatus.CANCELLED}
            events = [("run_cancelled", {"at_node": name})]
        elif (reason := budget_stop_reason(state, node=name)) is not None:
            budget_event: EventSpec = ("budget_exhausted", {"at_node": name, "reason": reason})
            partial_reason = state.partial_reason or reason
            action = budget_action(name, state)
            if action == BudgetAction.WRITE_WITHOUT_LLM and without_llm is not None:
                # OR-04: a limit never blocks the report; it is written without the model.
                await store.emit(state.run_id, *budget_event)
                await store.emit(state.run_id, "node_started", {"node": name, "llm": False})
                delta = await without_llm(
                    state.model_copy(update={"partial_reason": partial_reason})
                )
                if delta.get("status") != RunStatus.CANCELLED:
                    delta.setdefault("partial_reason", partial_reason)
                events = [("node_completed", {"node": name})]
            elif action == BudgetAction.WRITE_PARTIAL:
                delta = {"status": RunStatus.WRITING, "partial_reason": partial_reason}
                events = [budget_event]
            else:
                delta = {"status": RunStatus.PARTIAL, "partial_reason": partial_reason}
                events = [budget_event]
        else:
            await store.emit(state.run_id, "node_started", {"node": name})
            delta = await fn(state)
            events = [("node_completed", {"node": name})]

        new_state = state.model_copy(update=delta)
        if new_state.status != state.status:
            events.append(
                ("status_changed", {"from": state.status.value, "to": new_state.status.value})
            )
        if new_state.status.is_terminal:
            events.append(_terminal_event(new_state))
        await store.commit_node(state.run_id, name, new_state, events)
        log.info(
            "node committed",
            extra={"run_id": state.run_id, "node": name, "status": new_state.status.value},
        )
        return delta

    return node


def _terminal_event(state: RunState) -> EventSpec:
    return (
        "run_finished",
        {"status": state.status.value, "partial_reason": state.partial_reason},
    )


def _planner(deps: GraphDeps) -> NodeFn:
    async def planner(state: RunState) -> dict[str, Any]:
        result = await run_planner(deps.llm, state, retries=deps.validation_retries)
        usage = state.usage + result.usage
        if result.status == "error" or result.output is None:
            return {
                "status": RunStatus.FAILED,
                "usage": usage,
                "errors": [*state.errors, *result.errors],
            }
        plan = result.output
        return {
            "status": RunStatus.RESEARCHING,
            "plan": plan,
            "task_status": {t.id: TaskStatus.PENDING for t in plan.subtasks},
            "usage": usage,
        }

    return planner


def _researcher(deps: GraphDeps) -> NodeFn:
    research = deps.research
    if research is None:
        return _researcher_stub

    async def researcher(state: RunState) -> dict[str, Any]:
        return await run_researcher(state, research, deps.store)

    return researcher


def _verifier(deps: GraphDeps) -> NodeFn:
    if deps.evidence is None or deps.claims is None:
        return _verifier_stub

    async def verifier(state: RunState) -> dict[str, Any]:
        return await run_verifier(state, deps)

    return verifier


def _writer(deps: GraphDeps, *, llm_allowed: bool = True) -> NodeFn:
    if deps.evidence is None or deps.claims is None or deps.reports is None:
        return _writer_stub

    async def writer(state: RunState) -> dict[str, Any]:
        return await run_writer(state, deps, llm_allowed=llm_allowed)

    return writer


# --- Stubs: used only when the corresponding stores are not wired (old tests, partial setups).


async def _researcher_stub(state: RunState) -> dict[str, Any]:
    return {
        "status": RunStatus.VERIFYING,
        "task_status": {k: TaskStatus.SKIPPED for k in state.task_status},
    }


async def _verifier_stub(state: RunState) -> dict[str, Any]:
    return {"status": RunStatus.WRITING}


async def _writer_stub(state: RunState) -> dict[str, Any]:
    # Without verified claims no report can be published, so the honest outcome is PARTIAL.
    if state.evidence_ids:
        reason = "verification and writing not implemented yet"
    else:
        reason = "research stage not implemented yet"
    return {"status": RunStatus.PARTIAL, "partial_reason": state.partial_reason or reason}
