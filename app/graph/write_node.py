"""Writer node (FR-04, UI-03, OR-04, FR-05): report draft + citation gate + report built from the
database.

- input: committed RunState in WRITING; non-superseded claims from `deps.claims`, their
  evidence and sources from `deps.evidence`.
- LLM mode when `llm_allowed`, at least one SUPPORTED/CONTRADICTED claim exists and the LLM
  budget grants the reservation; the draft must pass the citation gate (app/agents/writer.py).
  Otherwise (budget or time exhausted, gate failed after retries, model error, nothing to cite)
  a deterministic report is built from the stored claims without the model.
- The report is always saved (also partial). Output: a state delta with report_id, usage and a
  terminal status: COMPLETED when the LLM report passed the gate, nothing limited the run and it
  has findings; else PARTIAL with a reason (an earlier partial_reason wins).
- A cancel observed before the model call or before saving ends the run CANCELLED without a
  report (UI-05); the evidence stays stored.
"""

import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from app.agents.report_builder import Mode, build_report, resolve_claims
from app.agents.writer import NODE, WriterClaim, failure_reason, write_draft
from app.graph.deps import GraphDeps
from app.graph.llm_budget import LLMBudget
from app.schemas.claims import Verdict
from app.schemas.common import RunStatus
from app.schemas.report import WriterOutput
from app.schemas.state import RunState

log = logging.getLogger(__name__)

NO_FINDINGS_REASON = "no supported findings"
_CITABLE = frozenset({Verdict.SUPPORTED, Verdict.CONTRADICTED})


def _dedup(ids: list[UUID]) -> list[UUID]:
    return list(dict.fromkeys(ids))


async def _cancelled(state: RunState, deps: GraphDeps) -> bool:
    control = await deps.store.check_control(state.run_id)  # raises LeaseLost
    if control.cancel_requested:
        await deps.store.emit(state.run_id, "run_cancelled", {"at_node": NODE})
        return True
    return False


async def run_writer(
    state: RunState, deps: GraphDeps, *, llm_allowed: bool = True
) -> dict[str, Any]:
    if deps.claims is None or deps.evidence is None or deps.reports is None:
        raise RuntimeError("writer node needs claim, evidence and report stores")
    run_id = state.run_id
    claims = await deps.claims.list_claims(run_id)
    linked = _dedup([link.evidence_id for c in claims for link in c.links])
    evidence = await deps.evidence.get_evidence(run_id, linked) if linked else []
    source_ids = _dedup([*state.source_ids, *(e.source_id for e in evidence)])
    sources = await deps.evidence.get_sources(run_id, source_ids) if source_ids else []
    views = resolve_claims(claims, {e.id: e for e in evidence}, {s.id: s for s in sources})

    usage = state.usage
    errors = list(state.errors)
    draft: WriterOutput | None = None
    writer_reason: str | None = None
    if llm_allowed and any(v.verdict in _CITABLE for v in views):
        if await _cancelled(state, deps):
            return {"status": RunStatus.CANCELLED}
        result = await write_draft(
            deps.llm,
            state,
            [WriterClaim.from_view(v) for v in views],
            budget=LLMBudget.from_state(state, deps.llm.model),
            max_tokens=deps.analysis.writer_max_output_tokens,
            retries=deps.validation_retries,
        )
        usage = usage + result.usage
        if result.output is not None:
            draft = result.output
        else:
            writer_reason = failure_reason(result.errors)
            errors.extend(result.errors)
            if result.errors and result.errors[0].code == "budget_exhausted":
                await deps.store.emit(
                    run_id, "budget_exhausted", {"at_node": NODE, "reason": writer_reason}
                )

    mode: Mode = "llm" if draft is not None else "deterministic"
    partial_reason = state.partial_reason or writer_reason
    if partial_reason is None and (draft is None or not draft.findings):
        partial_reason = NO_FINDINGS_REASON

    if await _cancelled(state, deps):
        return {"status": RunStatus.CANCELLED, "usage": usage, "errors": errors}

    doc, markdown = build_report(
        state.model_copy(update={"usage": usage}),
        claims,
        evidence,
        sources,
        draft,
        mode=mode,
        partial_reason=partial_reason,
        model=deps.llm.model,
        provider=deps.llm.provider,
        now=datetime.now(UTC),
    )
    record = await deps.reports.save_report(run_id, markdown, doc)
    await deps.store.emit(
        run_id,
        "report_ready",
        {"report_id": str(record.id), "version": record.version, "mode": doc.mode},
    )
    log.info(
        "report saved",
        extra={
            "run_id": run_id,
            "node": NODE,
            "status": f"{'complete' if doc.complete else 'partial'}/{doc.mode}",
        },
    )
    delta: dict[str, Any] = {"report_id": record.id, "usage": usage, "errors": errors}
    if doc.complete:
        delta["status"] = RunStatus.COMPLETED
    else:
        delta["status"] = RunStatus.PARTIAL
        delta["partial_reason"] = doc.partial_reason or NO_FINDINGS_REASON
    return delta
