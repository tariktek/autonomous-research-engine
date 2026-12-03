"""Verifier node (EV-04, EV-05): claim extraction + verification + re-research decision.

- input: committed RunState in VERIFYING (round r); evidence of each sub-task across rounds
  (`deps.evidence.task_results_all_rounds`). Round 0 looks at every plan task; round r > 0 only
  at `state.research_targets`. A target's older claims are superseded in the same transaction
  that stores its new claims, and only if at least one new claim was actually verified (not
  UNVERIFIED): a round stopped by budget, time, cancel or an error keeps the earlier results.
- per task (bounded by `limits.max_parallel`, one shared LLM budget): extract → verify →
  `deps.claims.add_claims` → `claims_verified` event (counts only). One task's failure never
  stops the others; LeaseLost propagates.
- output: a state delta for `_guarded` with claim_ids, usage, errors and the next status, decided
  by code (OR-04): CANCELLED if a cancel was observed; WRITING with `partial_reason` if the LLM
  budget or the time limit stopped the node; RESEARCHING (round + 1, `research_targets`) when a
  task has no SUPPORTED claim and rounds, tool calls, time and tokens remain; otherwise WRITING.

Resume (OR-02): claims a crashed attempt already stored for this round are reused, so a task is
not verified (and paid for) twice.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.agents.analysis_common import NODE, AnalysisContext, AnalysisGate, StopKind
from app.agents.claims import extract_claims
from app.agents.verifier import verify_claims
from app.graph.budget import Clock, utcnow
from app.graph.claim_store import ClaimStorePort
from app.graph.deps import GraphDeps
from app.graph.evidence_store import EvidenceStorePort
from app.graph.llm_budget import LLMBudget
from app.graph.store import LeaseLost
from app.schemas.claims import ClaimIn, ClaimRecord, Verdict
from app.schemas.common import ErrorInfo, RunStatus
from app.schemas.evidence import EvidenceRecord
from app.schemas.plan import SubTask
from app.schemas.state import RunState

log = logging.getLogger(__name__)

_COUNT_KEYS = {
    Verdict.SUPPORTED: "supported",
    Verdict.CONTRADICTED: "contradicted",
    Verdict.INSUFFICIENT: "insufficient",
    Verdict.UNVERIFIED: "unverified",
}


@dataclass
class _Outcome:
    task: SubTask
    ran: bool = False  # claims were extracted/verified (or reused) for this task
    crashed: bool = False
    claim_ids: list[UUID] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)
    errors: list[ErrorInfo] = field(default_factory=list)

    @property
    def supported(self) -> int:
        return self.verdicts.count(Verdict.SUPPORTED)

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(_COUNT_KEYS.values(), 0)
        for v in self.verdicts:
            out[_COUNT_KEYS[v]] += 1
        return out


def _first_leaf(group: BaseExceptionGroup[BaseException]) -> BaseException:
    exc: BaseException = group
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return exc


async def run_verifier(
    state: RunState, deps: GraphDeps, *, clock: Clock = utcnow
) -> dict[str, Any]:
    evidence_store, claim_store = deps.evidence, deps.claims
    if state.plan is None or evidence_store is None or claim_store is None:
        error = ErrorInfo(code="no_plan", message="verifier started without a plan", node=NODE)
        return {
            "status": RunStatus.WRITING,
            "research_targets": {},
            "errors": [*state.errors, error],
        }
    run_id, round_ = state.run_id, state.round
    if round_ == 0:
        tasks = list(state.plan.subtasks)
    else:
        tasks = [t for t in state.plan.subtasks if t.id in state.research_targets]

    evidence = await _task_evidence(evidence_store, run_id, [t.id for t in tasks])
    reused = await _claims_of_round(claim_store, run_id, round_, {t.id for t in tasks})

    budget = LLMBudget.from_state(state, deps.llm.model)
    gate = AnalysisGate.for_run(
        run_id=run_id,
        store=deps.store,
        started_at=state.started_at,
        max_seconds=state.limits.max_seconds,
        clock=clock,
    )
    ctx = AnalysisContext(
        run_id=run_id,
        llm=deps.llm,
        budget=budget,
        gate=gate,
        config=deps.analysis,
        retries=deps.validation_retries,
        round=round_,
        language=state.language,
    )
    semaphore = asyncio.Semaphore(state.limits.max_parallel)
    outcomes = {t.id: _Outcome(task=t) for t in tasks}

    async def run_one(task: SubTask) -> None:
        outcome = outcomes[task.id]
        if task.id in reused:
            outcome.ran = True
            outcome.claim_ids = [c.id for c in reused[task.id]]
            outcome.verdicts = [c.verdict for c in reused[task.id]]
            return
        if not evidence.get(task.id):
            return  # nothing to analyse; still a gap for the re-research decision
        async with semaphore:
            if await gate.check() is not None:
                return
            await deps.store.emit(run_id, "verification_started", {"task_id": task.id})
            try:
                await _analyse(task, evidence[task.id], ctx, claim_store, outcome)
            except LeaseLost:
                raise
            except Exception:
                log.exception("verification task crashed", extra={"run_id": run_id})
                outcome.crashed = True
                outcome.errors.append(
                    ErrorInfo(code="internal_error", message="verification task crashed", node=NODE)
                )
                return
            await deps.store.emit(
                run_id, "claims_verified", {"task_id": task.id, **outcome.counts()}
            )

    try:
        async with asyncio.TaskGroup() as tg:
            for task in tasks:
                tg.create_task(run_one(task))
    except BaseExceptionGroup as group:
        lease = group.subgroup(LeaseLost)
        raise _first_leaf(lease if lease is not None else group) from None

    claim_ids = list(state.claim_ids)
    errors = list(state.errors)
    for t in tasks:  # plan order, independent of completion order
        claim_ids.extend(i for i in outcomes[t.id].claim_ids if i not in claim_ids)
        errors.extend(outcomes[t.id].errors)
    delta: dict[str, Any] = {
        "claim_ids": claim_ids,
        "usage": state.usage + budget.spent,
        "errors": errors,
    }
    delta.update(await _next(state, deps, gate, budget, tasks, outcomes))
    return delta


async def _analyse(
    task: SubTask,
    evidence: list[EvidenceRecord],
    ctx: AnalysisContext,
    claim_store: ClaimStorePort,
    outcome: _Outcome,
) -> None:
    extracted = await extract_claims(task, evidence, ctx)
    outcome.errors.extend(extracted.errors)
    if extracted.output is None:
        return
    ex = extracted.output
    outcome.followups = ex.followup_queries
    stored: list[ClaimIn] = []
    if ex.candidates:
        verified = await verify_claims(task, ex.candidates, ex.passages, ctx)
        outcome.errors.extend(verified.errors)
        if verified.output is not None:
            stored.extend(verified.output.claims)
    stored.extend(ex.unverified)
    outcome.ran = True
    if stored:
        verified_any = any(c.verdict != Verdict.UNVERIFIED for c in stored)
        records = await claim_store.add_claims(
            ctx.run_id,
            stored,
            supersede_before_round=ctx.round if ctx.round > 0 and verified_any else None,
        )
        outcome.claim_ids = [r.id for r in records]
        outcome.verdicts = [r.verdict for r in records]


async def _task_evidence(
    store: EvidenceStorePort, run_id: UUID, task_keys: list[str]
) -> dict[str, list[EvidenceRecord]]:
    """Evidence rows per task across all research rounds, newest round first."""
    results = await store.task_results_all_rounds(run_id)
    ids_per_task: dict[str, list[UUID]] = {}
    for key in task_keys:
        ids: list[UUID] = []
        for res in reversed(results.get(key, [])):
            ids.extend(res.evidence_ids)
        ids_per_task[key] = list(dict.fromkeys(ids))
    all_ids = list(dict.fromkeys(i for ids in ids_per_task.values() for i in ids))
    records = {r.id: r for r in await store.get_evidence(run_id, all_ids)} if all_ids else {}
    return {k: [records[i] for i in ids if i in records] for k, ids in ids_per_task.items()}


async def _claims_of_round(
    store: ClaimStorePort, run_id: UUID, round_: int, task_keys: set[str]
) -> dict[str, list[ClaimRecord]]:
    out: dict[str, list[ClaimRecord]] = {}
    for c in await store.list_claims(run_id):
        if c.round == round_ and c.task_key in task_keys:
            out.setdefault(c.task_key, []).append(c)
    return out


async def _next(
    state: RunState,
    deps: GraphDeps,
    gate: AnalysisGate,
    budget: LLMBudget,
    tasks: list[SubTask],
    outcomes: dict[str, _Outcome],
) -> dict[str, Any]:
    """Deterministic transition: cancel > budget/time stop > re-research > write."""
    run_id, limits = state.run_id, state.limits
    if gate.stopped == StopKind.CANCELLED:
        await deps.store.emit(run_id, "run_cancelled", {"at_node": NODE})
        return {"status": RunStatus.CANCELLED}
    if gate.stopped is not None:
        reason = gate.reason or "LLM budget exhausted"
        await deps.store.emit(run_id, "analysis_stopped", {"reason": reason})
        return {"status": RunStatus.WRITING, "partial_reason": reason, "research_targets": {}}

    gaps = [t for t in tasks if not outcomes[t.id].crashed and outcomes[t.id].supported == 0]
    analysis = deps.analysis
    per_round_tokens = 2 * (analysis.claims_max_output_tokens + analysis.verifier_max_output_tokens)
    can_research = (
        state.round < limits.max_research_rounds
        and state.usage.tool_calls < limits.max_tool_calls
        and gate.time_left()
        and budget.tokens_left >= per_round_tokens
        and budget.cost_left > 0
    )
    if gaps and can_research:
        targets = {t.id: outcomes[t.id].followups or [t.question] for t in gaps}
        next_round = state.round + 1
        await deps.store.emit(
            run_id, "research_round_scheduled", {"round": next_round, "tasks": list(targets)}
        )
        return {
            "status": RunStatus.RESEARCHING,
            "round": next_round,
            "research_targets": targets,
        }
    return {"status": RunStatus.WRITING, "research_targets": {}}
