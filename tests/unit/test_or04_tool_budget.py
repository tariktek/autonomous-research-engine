"""OR-04 / FR-05: shared tool budget and the per-call guard (lease, cancel, time, budget)."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.graph.budget import StopKind, ToolBudget, ToolGuard
from app.graph.store import InMemoryRunStore, LeaseLost
from app.schemas.common import Usage
from app.schemas.runs import RunLimits


async def test_or04_budget_reserve_is_atomic_under_concurrency() -> None:
    budget = ToolBudget(7)

    async def grab() -> bool:
        await asyncio.sleep(0)
        return await budget.reserve()

    results = await asyncio.gather(*(grab() for _ in range(20)))
    assert sum(results) == 7
    assert budget.used == 7 and budget.remaining == 0


def test_negative_budget_is_zero() -> None:
    assert ToolBudget(-3).remaining == 0


def _guard(make_state, store: InMemoryRunStore, now: datetime | None = None, **state_kw):  # type: ignore[no-untyped-def]
    state = make_state(**state_kw)
    clock = (lambda: now) if now is not None else (lambda: datetime.now(UTC))
    return state, ToolGuard.from_state(state, store, clock=clock)


async def test_or04_guard_budget_from_limits_minus_usage(make_state) -> None:
    store = InMemoryRunStore()
    _, guard = _guard(
        make_state, store, limits=RunLimits(max_tool_calls=5), usage=Usage(tool_calls=3)
    )
    assert (await guard.before_tool_call()).proceed
    assert (await guard.before_tool_call()).proceed
    gate = await guard.before_tool_call()
    assert not gate.proceed and gate.stop == StopKind.TOOL_BUDGET
    assert gate.reason == "tool call limit reached (5)"
    assert guard.limit_reason == gate.reason and not guard.cancelled
    assert guard.budget.used == 2


async def test_fr05_guard_cancel_is_sticky(make_state) -> None:
    store = InMemoryRunStore()
    state, guard = _guard(make_state, store)
    assert (await guard.before_tool_call()).proceed
    store.cancel.add(state.run_id)
    gate = await guard.before_tool_call()
    assert gate.stop == StopKind.CANCELLED and guard.cancelled
    assert guard.limit_reason is None
    store.cancel.clear()
    assert not (await guard.before_tool_call()).proceed  # sticky
    assert not (await guard.can_start()).proceed
    assert guard.budget.used == 1


async def test_or04_guard_time_limit(make_state) -> None:
    store = InMemoryRunStore()
    started = datetime(2026, 12, 1, tzinfo=UTC)
    _, guard = _guard(
        make_state,
        store,
        now=started + timedelta(seconds=31),
        limits=RunLimits(max_seconds=30),
        started_at=started,
    )
    gate = await guard.can_start()
    assert gate.stop == StopKind.TIME and gate.reason == "time limit reached (30s)"
    assert guard.budget.used == 0


async def test_guard_without_start_time_has_no_deadline(make_state) -> None:
    _, guard = _guard(make_state, InMemoryRunStore())
    assert guard.deadline is None
    assert (await guard.can_start()).proceed
    assert guard.budget.used == 0  # can_start does not reserve


async def test_guard_lease_lost_raises(make_state) -> None:
    store = InMemoryRunStore()
    state, guard = _guard(make_state, store)
    store.lost.add(state.run_id)
    with pytest.raises(LeaseLost):
        await guard.before_tool_call()


async def test_can_start_refuses_when_budget_empty(make_state) -> None:
    _, guard = _guard(
        make_state,
        InMemoryRunStore(),
        limits=RunLimits(max_tool_calls=2),
        usage=Usage(tool_calls=2),
    )
    gate = await guard.can_start()
    assert gate.stop == StopKind.TOOL_BUDGET
    assert guard.run_id != uuid.UUID(int=0)


async def test_or04_guard_tallies_granted_calls_per_task(make_state) -> None:
    store = InMemoryRunStore()
    _, guard = _guard(make_state, store, limits=RunLimits(max_tool_calls=3))
    assert (await guard.before_tool_call("t1")).proceed
    assert (await guard.before_tool_call("t1")).proceed
    assert (await guard.before_tool_call()).proceed  # untagged calls still use the budget
    assert not (await guard.before_tool_call("t2")).proceed  # refused calls are not tallied
    assert (guard.calls_for("t1"), guard.calls_for("t2"), guard.budget.used) == (2, 0, 3)
