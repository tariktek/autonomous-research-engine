"""Writer node (FR-04, UI-03): report draft + citation gate + report built from the database.

Sprint 3 placeholder: the real implementation replaces `run_writer`. Contract:
- input: committed RunState in WRITING; non-superseded claims from `deps.claims`, their
  evidence and sources from `deps.evidence`.
- `llm_allowed=False` (budget or time exhausted) → deterministic report without the model.
- output: a state delta with report_id, usage and a terminal status: COMPLETED when the LLM
  report passed the citation gate and nothing limited the run, else PARTIAL with a reason.
"""

from typing import Any

from app.graph.deps import GraphDeps
from app.schemas.common import RunStatus
from app.schemas.state import RunState


async def run_writer(
    state: RunState, deps: GraphDeps, *, llm_allowed: bool = True
) -> dict[str, Any]:
    # Without verified claims no report can be published, so the honest outcome is PARTIAL.
    if state.evidence_ids:
        reason = "verification and writing not implemented yet"
    else:
        reason = "research stage not implemented yet"
    return {"status": RunStatus.PARTIAL, "partial_reason": state.partial_reason or reason}
