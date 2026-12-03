"""Verifier node (EV-04, EV-05): claim extraction + verification + re-research decision.

Sprint 3 placeholder: the real implementation replaces `run_verifier`. Contract:
- input: committed RunState in VERIFYING (round r); evidence of each sub-task across rounds
  (`deps.evidence.task_results_all_rounds`), on round r > 0 only `state.research_targets`.
- output: a state delta for `_guarded` with claim_ids, usage, errors and the next status:
  RESEARCHING (round + 1, research_targets set) when a gap exists, rounds and budget remain;
  otherwise WRITING. Never a terminal status except CANCELLED (cancel observed mid-node).
"""

from typing import Any

from app.graph.deps import GraphDeps
from app.schemas.common import RunStatus
from app.schemas.state import RunState


async def run_verifier(state: RunState, deps: GraphDeps) -> dict[str, Any]:
    return {"status": RunStatus.WRITING}
