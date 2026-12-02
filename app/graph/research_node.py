"""Researcher node: schedules sub-tasks with bounded concurrency and merges their results
deterministically by task id (OR-01), skipping tasks finished before a crash (OR-02).

- A task starts once all of its `depends_on` tasks have finished (DONE or FAILED) or will never
  start; at most `limits.max_parallel` tasks run at the same time.
- Each finished task is saved immediately (`save_task_result`), so a resumed node reuses it.
- One task's failure never cancels its siblings; LeaseLost stops everything and propagates.
- The node returns a state delta; `_guarded` commits it atomically with the checkpoint.
"""

import asyncio
import logging
from typing import Any
from uuid import UUID

from app.agents.researcher import (
    NODE,
    ResearchContext,
    ResearchDeps,
    research_task,
)
from app.graph.budget import ToolGuard
from app.graph.store import LeaseLost, RunStorePort
from app.schemas.agent import AgentResult
from app.schemas.common import ErrorInfo, RunStatus, TaskStatus, Usage
from app.schemas.evidence import TaskResearchResult
from app.schemas.plan import SubTask
from app.schemas.state import RunState

log = logging.getLogger(__name__)

NO_EVIDENCE_REASON = "research found no usable evidence"
_FINISHED = frozenset({TaskStatus.DONE, TaskStatus.FAILED})


def _dedup(ids: list[UUID]) -> list[UUID]:
    return list(dict.fromkeys(ids))


def _first_leaf(group: BaseExceptionGroup[BaseException]) -> BaseException:
    exc: BaseException = group
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return exc


async def run_researcher(
    state: RunState, research: ResearchDeps, store: RunStorePort
) -> dict[str, Any]:
    plan = state.plan
    if plan is None:
        return {
            "status": RunStatus.FAILED,
            "errors": [
                *state.errors,
                ErrorInfo(code="no_plan", message="researcher started without a plan", node=NODE),
            ],
        }
    run_id = state.run_id
    plan_ids = {t.id for t in plan.subtasks}

    # OR-02: results saved before a crash are reused. Those not yet merged into the committed
    # state (task status still open) also bring their usage, ids and errors into this merge.
    stored = {
        k: v
        for k, v in (await research.evidence.load_task_results(run_id)).items()
        if k in plan_ids
    }
    committed = {k for k, s in state.task_status.items() if s in _FINISHED}
    carried = {k: v for k, v in stored.items() if k not in committed}
    skip = committed | set(stored)

    base_usage = sum((r.usage for r in carried.values()), state.usage)
    guard = ToolGuard.from_state(
        state, store, tool_calls_used=base_usage.tool_calls, clock=research.clock
    )
    ctx = ResearchContext(
        run_id=run_id,
        deps=research,
        guard=guard,
        source_preferences=tuple(state.source_preferences),
    )

    new_results: dict[str, TaskResearchResult] = {}
    finished = {t.id: asyncio.Event() for t in plan.subtasks}
    for k in skip:
        finished[k].set()
    semaphore = asyncio.Semaphore(state.limits.max_parallel)

    async def run_one(task: SubTask) -> None:
        try:
            for dep in task.depends_on:
                await finished[dep].wait()
            async with semaphore:
                if not (await guard.can_start()).proceed:
                    return
                await store.emit(run_id, "task_started", {"task_id": task.id})
                result = await _run_task_safely(task, ctx)
                if result.output is None:
                    reason = result.errors[0].message if result.errors else "stopped"
                    await store.emit(run_id, "task_stopped", {"task_id": task.id, "reason": reason})
                    return
                out = result.output
                await research.evidence.save_task_result(run_id, out)
                new_results[task.id] = out
                await store.emit(
                    run_id,
                    "task_completed",
                    {
                        "task_id": task.id,
                        "status": out.status,
                        "sources": len(out.source_ids),
                        "evidence": len(out.evidence_ids),
                        "note": out.note,
                    },
                )
        finally:
            finished[task.id].set()

    pending = [t for t in plan.subtasks if t.id not in skip]
    try:
        async with asyncio.TaskGroup() as tg:
            for task in pending:
                tg.create_task(run_one(task))
    except BaseExceptionGroup as group:
        lease = group.subgroup(LeaseLost)
        raise _first_leaf(lease if lease is not None else group) from None

    delta = _merge(state, plan.subtasks, stored, carried, new_results)
    delta["status"], reason = await _next_status(state, store, guard, delta["evidence_ids"])
    if reason is not None:
        delta["partial_reason"] = reason
    return delta


async def _run_task_safely(task: SubTask, ctx: ResearchContext) -> AgentResult[TaskResearchResult]:
    try:
        return await research_task(task, ctx)
    except LeaseLost:
        raise
    except Exception:
        # Last resort: research_task already turns its own crashes into a FAILED result. The
        # tool calls this task was granted still count (the guard tallies them per task).
        log.exception("research task crashed", extra={"run_id": ctx.run_id, "task_id": task.id})
        out = TaskResearchResult(
            task_key=task.id,
            status="FAILED",
            queries=[],
            usage=Usage(tool_calls=ctx.guard.calls_for(task.id)),
            errors=[ErrorInfo(code="internal_error", message="research task crashed", node=NODE)],
            note="internal error",
        )
        return AgentResult[TaskResearchResult](
            status="error",
            run_id=ctx.run_id,
            task_id=task.id,
            output=out,
            usage=out.usage,
            errors=out.errors,
        )


def _merge(
    state: RunState,
    subtasks: list[SubTask],
    stored: dict[str, TaskResearchResult],
    carried: dict[str, TaskResearchResult],
    new_results: dict[str, TaskResearchResult],
) -> dict[str, Any]:
    """Merge task results in plan order (independent of completion order)."""
    task_status = dict(state.task_status)
    usage = state.usage
    errors = list(state.errors)
    sources = list(state.source_ids)
    evidence = list(state.evidence_ids)
    for t in subtasks:
        r = new_results.get(t.id) or stored.get(t.id)
        if r is not None:
            task_status[t.id] = TaskStatus(r.status)
            sources.extend(r.source_ids)
            evidence.extend(r.evidence_ids)
        elif task_status.get(t.id) not in _FINISHED:
            task_status[t.id] = TaskStatus.PENDING  # never started (cancel / limit)
        fresh = new_results.get(t.id) or carried.get(t.id)
        if fresh is not None:  # not yet counted in the committed state
            usage = usage + fresh.usage
            errors.extend(fresh.errors)
    return {
        "task_status": task_status,
        "usage": usage,
        "errors": errors,
        "source_ids": _dedup(sources),
        "evidence_ids": _dedup(evidence),
    }


async def _next_status(
    state: RunState, store: RunStorePort, guard: ToolGuard, evidence_ids: list[UUID]
) -> tuple[RunStatus, str | None]:
    """Deterministic transition after research: cancel > limit > evidence found > none."""
    if guard.cancelled:
        await store.emit(state.run_id, "run_cancelled", {"at_node": NODE})
        return RunStatus.CANCELLED, None
    if (reason := guard.limit_reason) is not None:
        await store.emit(
            state.run_id,
            "tool_budget_exhausted",
            {
                "reason": reason,
                "limit": str(guard.stopped.stop) if guard.stopped else None,
                "tool_calls_this_node": guard.budget.used,
            },
        )
        return RunStatus.PARTIAL, reason
    if evidence_ids:
        return RunStatus.VERIFYING, None
    return RunStatus.PARTIAL, NO_EVIDENCE_REASON
