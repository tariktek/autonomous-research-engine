"""Supervisor: deterministic routing and budget guard (SRS §03 Supervisor, §04, OR-04, FR-05).

No LLM decides state transitions. The router maps the current status to the next node; the
guard runs before every node and decides what a reached limit means at that node:

- planner: nothing collected yet → PARTIAL with the reason;
- researcher / verifier with evidence → WRITING with the reason, so a partial report is written
  from what was collected (without evidence → PARTIAL);
- writer: never blocked — it runs without the model (deterministic report).

The tool-call limit only stops nodes that make tool calls (the researcher); the verifier and
writer make none. A cancel always ends the run CANCELLED at once (no report, evidence kept).
"""

from datetime import UTC, datetime
from enum import StrEnum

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

TOOL_NODES = frozenset({"researcher"})


def route(state: RunState) -> str:
    if state.status.is_terminal:
        return END
    return NODE_FOR_STATUS[state.status]


def budget_stop_reason(
    state: RunState, now: datetime | None = None, *, node: str | None = None
) -> str | None:
    """Return why the run must stop before starting new work, or None to continue.

    With `node`, the tool-call limit is checked only for nodes that make tool calls."""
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
    if (node is None or node in TOOL_NODES) and usage.tool_calls >= limits.max_tool_calls:
        return f"tool call limit reached ({limits.max_tool_calls})"
    return None


class BudgetAction(StrEnum):
    STOP = "stop"  # end the run PARTIAL now (nothing to report from)
    WRITE_PARTIAL = "write_partial"  # go to WRITING; partial report from collected evidence
    WRITE_WITHOUT_LLM = "write_without_llm"  # run the writer in deterministic mode


def budget_action(node: str, state: RunState) -> BudgetAction:
    """What a reached time/token/cost/tool limit means before `node` runs."""
    if node == "writer":
        return BudgetAction.WRITE_WITHOUT_LLM
    if node in ("researcher", "verifier") and state.evidence_ids:
        return BudgetAction.WRITE_PARTIAL
    return BudgetAction.STOP
