"""Supervisor: deterministic routing and budget guard (SRS §03 Supervisor, §04, OR-04).

No LLM decides state transitions. The router maps the current status to the next node; the
guard runs before every node and can end the run (cancel, time or budget limit).
"""

from datetime import UTC, datetime

from app.schemas.common import RunStatus
from app.schemas.state import RunState

END = "__end__"

NODE_FOR_STATUS: dict[RunStatus, str] = {
    RunStatus.QUEUED: "planner",
    RunStatus.PLANNING: "planner",
    RunStatus.RESEARCHING: "researcher",
    RunStatus.VERIFYING: "verifier",
    RunStatus.WRITING: "writer",
}


def route(state: RunState) -> str:
    if state.status.is_terminal:
        return END
    return NODE_FOR_STATUS[state.status]


def budget_stop_reason(state: RunState, now: datetime | None = None) -> str | None:
    """Return why the run must stop before starting new work, or None to continue."""
    limits = state.limits
    usage = state.usage
    if state.started_at is not None:
        elapsed = ((now or datetime.now(UTC)) - state.started_at).total_seconds()
        if elapsed >= limits.max_seconds:
            return f"time limit reached ({limits.max_seconds}s)"
    if usage.total_tokens >= limits.max_tokens:
        return f"token limit reached ({limits.max_tokens})"
    if usage.cost_usd >= limits.max_cost_usd:
        return f"cost limit reached ({limits.max_cost_usd} USD)"
    if usage.tool_calls >= limits.max_tool_calls:
        return f"tool call limit reached ({limits.max_tool_calls})"
    return None
