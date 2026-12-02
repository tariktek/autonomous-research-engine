"""Deterministic tool-call guard for the research stage (OR-04 basics, FR-05).

The Supervisor owns the budget, not the model. Before every search or fetch the Researcher asks
`ToolGuard.before_tool_call()`, which in this order:

1. checks the worker lease and the cancel flag (`RunStorePort.check_control`; LeaseLost propagates),
2. checks the run's wall-clock limit (`started_at + limits.max_seconds`),
3. reserves one unit from the shared `ToolBudget` (one search or one fetch = one tool call;
   retries inside a tool adapter do not count).

Once a stop is observed it is sticky: every later call is refused without touching the store,
so no new tool call is issued after a cancel or an exhausted limit.

Granted calls are also tallied per sub-task (`calls_for`), so a task that crashes mid-way still
reports the calls it already spent.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import UUID

from app.graph.store import RunStorePort
from app.schemas.state import RunState

Clock = Callable[[], datetime]


def utcnow() -> datetime:
    return datetime.now(UTC)


class ToolBudget:
    """Remaining tool calls for one node execution, shared by parallel sub-tasks."""

    def __init__(self, remaining: int) -> None:
        self._remaining = max(0, remaining)
        self._lock = asyncio.Lock()
        self.used = 0

    @property
    def remaining(self) -> int:
        return self._remaining

    async def reserve(self) -> bool:
        """Take one tool call from the budget; False when nothing is left."""
        async with self._lock:
            if self._remaining <= 0:
                return False
            self._remaining -= 1
            self.used += 1
            return True


class StopKind(StrEnum):
    CANCELLED = "cancelled"
    TIME = "time"
    TOOL_BUDGET = "tool_budget"


@dataclass(frozen=True)
class ToolGate:
    proceed: bool
    stop: StopKind | None = None
    reason: str | None = None


_GO = ToolGate(proceed=True)


class ToolGuard:
    def __init__(
        self,
        *,
        run_id: UUID,
        store: RunStorePort,
        budget: ToolBudget,
        max_tool_calls: int,
        deadline: datetime | None,
        max_seconds: int,
        clock: Clock = utcnow,
    ) -> None:
        self.run_id = run_id
        self.store = store
        self.budget = budget
        self.max_tool_calls = max_tool_calls
        self.deadline = deadline
        self.max_seconds = max_seconds
        self.clock = clock
        self._stop: ToolGate | None = None
        self._per_task: dict[str, int] = {}

    @classmethod
    def from_state(
        cls,
        state: RunState,
        store: RunStorePort,
        *,
        tool_calls_used: int | None = None,
        clock: Clock = utcnow,
    ) -> "ToolGuard":
        limits = state.limits
        used = state.usage.tool_calls if tool_calls_used is None else tool_calls_used
        deadline = (
            state.started_at + timedelta(seconds=limits.max_seconds)
            if state.started_at is not None
            else None
        )
        return cls(
            run_id=state.run_id,
            store=store,
            budget=ToolBudget(limits.max_tool_calls - used),
            max_tool_calls=limits.max_tool_calls,
            deadline=deadline,
            max_seconds=limits.max_seconds,
            clock=clock,
        )

    # ------------------------------------------------------------------ state

    @property
    def stopped(self) -> ToolGate | None:
        return self._stop

    def calls_for(self, task_key: str) -> int:
        """Tool calls granted to one sub-task during this node execution."""
        return self._per_task.get(task_key, 0)

    @property
    def cancelled(self) -> bool:
        return self._stop is not None and self._stop.stop == StopKind.CANCELLED

    @property
    def limit_reason(self) -> str | None:
        """Why a budget/time limit stopped work, or None (cancel is reported separately)."""
        if self._stop is None or self._stop.stop == StopKind.CANCELLED:
            return None
        return self._stop.reason

    def _halt(self, kind: StopKind, reason: str) -> ToolGate:
        if self._stop is None:
            self._stop = ToolGate(proceed=False, stop=kind, reason=reason)
        return self._stop

    async def _check_control_and_time(self) -> ToolGate | None:
        control = await self.store.check_control(self.run_id)  # raises LeaseLost
        if control.cancel_requested:
            return self._halt(StopKind.CANCELLED, "cancel requested")
        if self.deadline is not None and self.clock() >= self.deadline:
            return self._halt(StopKind.TIME, f"time limit reached ({self.max_seconds}s)")
        return None

    def _budget_reason(self) -> str:
        return f"tool call limit reached ({self.max_tool_calls})"

    # ------------------------------------------------------------------ gates

    async def can_start(self) -> ToolGate:
        """Whether a new sub-task may start. Does not reserve budget."""
        if self._stop is not None:
            return self._stop
        if (gate := await self._check_control_and_time()) is not None:
            return gate
        if self.budget.remaining <= 0:
            return self._halt(StopKind.TOOL_BUDGET, self._budget_reason())
        return _GO

    async def before_tool_call(self, task_key: str | None = None) -> ToolGate:
        """Gate one tool call: lease/cancel → time → reserve one budget unit. A granted call is
        tallied under `task_key` when given."""
        if self._stop is not None:
            return self._stop
        if (gate := await self._check_control_and_time()) is not None:
            return gate
        if not await self.budget.reserve():
            return self._halt(StopKind.TOOL_BUDGET, self._budget_reason())
        if task_key is not None:
            self._per_task[task_key] = self._per_task.get(task_key, 0) + 1
        return _GO
