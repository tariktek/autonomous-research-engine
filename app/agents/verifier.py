"""Verifier (EV-04, EV-05; LLM purpose "verifier"). Tool permission: evidence read + LLM.

One call per sub-task: the extracted claims (C1..Cn, each with its quote and cited E handles) and
the task's evidence pool (E1..En), so the model can also point at contradicting passages. The
model proposes a verdict with links; code has the last word (EV-04):

- A link whose quote is not found (case/whitespace-normalized) in its passage, or is shorter
  than 20 characters / 4 words, is dropped.
- SUPPORTED needs a remaining `supports` link to a fetched (non-snippet) passage. Snippet-only
  support → INSUFFICIENT `snippet_only`; no valid support → INSUFFICIENT `quote_not_found`.
  Valid fetched links on both sides → CONTRADICTED `conflicting_evidence`. A number of the claim
  that none of the fetched supporting quotes contains → INSUFFICIENT `numbers_not_in_quote`.
- CONTRADICTED needs a remaining `contradicts` link to a fetched passage; the `supports` links
  stay with their conditions, so both views are stored (EV-05, no forced reconciliation).
  Otherwise INSUFFICIENT.
- Invalid output (unknown handle, a claim judged twice or not at all) is retried with feedback;
  after the retries every claim of the task is UNVERIFIED `verifier_error`. A refused budget
  reservation leaves them UNVERIFIED `budget_exhausted`.
"""

import logging
import re
import time
from typing import Any

from pydantic import BaseModel

from app.agents.analysis_common import (
    MAX_CONDITION_CHARS,
    MAX_QUOTE_CHARS,
    NODE,
    AnalysisContext,
    Passage,
    collapse,
    evidence_section,
    numbers_backed,
    quote_in,
    safe_code,
    show_handle,
)
from app.agents.claims import CandidateClaim
from app.agents.structured import StructuredCallError, call_structured
from app.agents.untrusted import UNTRUSTED_RULES, new_nonce, wrap
from app.graph.llm_budget import BudgetExhausted
from app.llm.fake import register_default
from app.schemas.agent import AgentResult
from app.schemas.claims import (
    ClaimEvidenceIn,
    ClaimIn,
    EvidenceRelation,
    Verdict,
    VerifierJudgement,
    VerifierOutput,
)
from app.schemas.common import ErrorInfo, Usage
from app.schemas.plan import SubTask

log = logging.getLogger(__name__)

PROMPT_VERSION = "verifier-v2"
PURPOSE = "verifier"
MAX_EXPLANATION_CHARS = 1000

SYSTEM = """\
You verify factual claims against web evidence for a cited technical research report.

For every claim (C1, C2, ...) return exactly one judgement:
- SUPPORTED: a passage states the claim. Add a "supports" link to it.
- CONTRADICTED: a passage states something incompatible (a different number for the same
  quantity, the opposite fact). Add the "contradicts" link and keep the "supports" links too;
  put the measurement condition, version or date of each passage in its link's condition. Do not
  pick a winner: both views are reported.
- INSUFFICIENT: the passages do not settle the claim.

Rules:
- links: evidence handle (E1, E2, ...), relation (supports, contradicts or context), quote and
  condition. Use only handles that appear in the prompt; never invent handles, sources or URLs.
- quote: copy the exact text from that passage, character for character: a whole sentence or
  clause of at least four words that contains the claim's numbers. A link whose quote is not in
  the passage, or is too short, is discarded; a SUPPORTED claim whose numbers are not in its
  supporting quotes becomes INSUFFICIENT.
- Passages with method="snippet" are search-engine summaries and cannot support a claim alone.
- explanation: one or two sentences, no new facts.
- Judge only from the passages, not from your own knowledge.

{untrusted_rules}"""

_REASON_TEXT = {
    "quote_not_found": "No cited passage contains the quoted text for this verdict.",
    "snippet_only": "Only search-engine snippets back this verdict; a fetched source is needed.",
    "conflicting_evidence": "Fetched passages both support and contradict the claim.",
    "numbers_not_in_quote": "The supporting quotes do not contain the claim's numbers.",
}


class VerificationOutput(BaseModel):
    claims: list[ClaimIn]  # in candidate order


def build_prompt(
    task: SubTask, claims: list[CandidateClaim], passages: list[Passage], nonce: str
) -> str:
    claim_blocks = "\n".join(
        wrap(
            c.handle,
            f"claim: {c.text}\nconditions: {c.conditions or 'none'}\nquote: {c.quote}",
            nonce,
            cites=" ".join(c.evidence),
        )
        for c in claims
    )
    claim_handles = ", ".join(c.handle for c in claims)
    return (
        "Sub-task question:\n"
        f"{wrap('TASK', task.question, nonce)}\n\n"
        f"Claims to verify ({claim_handles}):\n{claim_blocks}\n\n"
        f"Evidence passages ({', '.join(p.handle for p in passages)}):\n"
        f"{evidence_section(passages, nonce)}\n\n"
        f"Return exactly one judgement for each of {claim_handles}."
    )


def _validator(claims: list[CandidateClaim], passages: list[Passage]) -> Any:
    expected = [c.handle for c in claims]
    known = {p.handle for p in passages}

    def validate(out: VerifierOutput) -> VerifierOutput:
        seen: set[str] = set()
        for j in out.judgements:
            if j.claim not in expected:
                raise ValueError(
                    f"judgement for {show_handle(j.claim)}, which is not a claim in the prompt. "
                    f"Judge only: {', '.join(expected)}"
                )
            if j.claim in seen:
                raise ValueError(f"{j.claim} is judged more than once")
            seen.add(j.claim)
            for link in j.links:
                if link.evidence not in known:
                    raise ValueError(
                        f"{j.claim} links {show_handle(link.evidence)}, which is not in the "
                        f"prompt (fabricated citation). Use only: {', '.join(sorted(known))}"
                    )
        missing = [h for h in expected if h not in seen]
        if missing:
            raise ValueError(f"missing judgements for {', '.join(missing)}")
        return out

    return validate


def apply_rules(
    judgement: VerifierJudgement, passages: dict[str, Passage], claim_text: str
) -> tuple[Verdict, str | None, list[ClaimEvidenceIn]]:
    """Deterministic EV-04/EV-05 checks on one model judgement (handles already validated).
    Returns (verdict, reason_code, links that survived)."""
    kept: list[tuple[Passage, ClaimEvidenceIn]] = []
    seen: set[tuple[str, str]] = set()
    for link in judgement.links:
        key = (link.evidence, link.relation)
        passage = passages[link.evidence]
        if key in seen or not quote_in(link.quote, passage.record.passage):
            continue
        seen.add(key)
        kept.append(
            (
                passage,
                ClaimEvidenceIn(
                    evidence_id=passage.evidence_id,
                    relation=EvidenceRelation(link.relation),
                    quote=link.quote.strip()[:MAX_QUOTE_CHARS],
                    condition=collapse(link.condition)[:MAX_CONDITION_CHARS],
                ),
            )
        )

    def relation(rel: EvidenceRelation, *, fetched_only: bool) -> bool:
        return any(ln.relation == rel and not (fetched_only and p.is_snippet) for p, ln in kept)

    supports = relation(EvidenceRelation.SUPPORTS, fetched_only=False)
    firm_supports = relation(EvidenceRelation.SUPPORTS, fetched_only=True)
    contradicts = relation(EvidenceRelation.CONTRADICTS, fetched_only=False)
    firm_contradicts = relation(EvidenceRelation.CONTRADICTS, fetched_only=True)
    links = [ln for _, ln in kept]

    if judgement.verdict == "SUPPORTED":
        if firm_supports and firm_contradicts:
            return Verdict.CONTRADICTED, "conflicting_evidence", links
        if firm_supports:
            firm_quotes = [
                ln.quote
                for p, ln in kept
                if ln.relation == EvidenceRelation.SUPPORTS and not p.is_snippet
            ]
            if not numbers_backed(claim_text, firm_quotes):
                return Verdict.INSUFFICIENT, "numbers_not_in_quote", links
            return Verdict.SUPPORTED, None, links
        return Verdict.INSUFFICIENT, ("snippet_only" if supports else "quote_not_found"), links
    if judgement.verdict == "CONTRADICTED":
        if firm_contradicts:
            return Verdict.CONTRADICTED, None, links
        return Verdict.INSUFFICIENT, ("snippet_only" if contradicts else "quote_not_found"), links
    return Verdict.INSUFFICIENT, None, links


def unverified(
    task: SubTask, claims: list[CandidateClaim], round_: int, reason: str
) -> list[ClaimIn]:
    """Claims that could not be verified (verifier error, budget, time, cancel)."""
    return [
        ClaimIn(
            task_key=task.id,
            round=round_,
            text=c.text,
            conditions=c.conditions,
            verdict=Verdict.UNVERIFIED,
            explanation="Verification did not run to completion.",
            reason_code=reason,
        )
        for c in claims
    ]


async def verify_claims(
    task: SubTask,
    claims: list[CandidateClaim],
    evidence_pool: list[Passage],
    ctx: AnalysisContext,
) -> AgentResult[VerificationOutput]:
    def fail(
        code: str, reason: str, usage: Usage, *, retryable: bool = False
    ) -> AgentResult[VerificationOutput]:
        return AgentResult[VerificationOutput](
            status="error",
            run_id=ctx.run_id,
            task_id=task.id,
            output=VerificationOutput(claims=unverified(task, claims, ctx.round, reason)),
            usage=usage,
            errors=[
                ErrorInfo(
                    code=code,
                    message=f"verification failed: {code}",
                    node=NODE,
                    retryable=retryable,
                )
            ],
        )

    if not claims:
        return AgentResult[VerificationOutput](
            status="ok", run_id=ctx.run_id, task_id=task.id, output=VerificationOutput(claims=[])
        )
    if (stop := await ctx.gate.check()) is not None:
        return fail(stop.value, stop.value, Usage())

    nonce = new_nonce()
    started = time.monotonic()
    try:
        out, usage, attempts = await call_structured(
            ctx.llm,
            system=SYSTEM.format(untrusted_rules=UNTRUSTED_RULES),
            prompt=build_prompt(task, claims, evidence_pool, nonce),
            output_type=VerifierOutput,
            purpose=PURPOSE,
            validate=_validator(claims, evidence_pool),
            retries=ctx.retries,
            budget=ctx.budget,
            max_tokens=ctx.config.verifier_max_output_tokens,
        )
    except StructuredCallError as exc:
        code = safe_code(exc.error.code)
        _log(ctx, task, started, "error", attempts=exc.attempts, error_code=code)
        if isinstance(exc.error, BudgetExhausted):
            ctx.gate.halt_budget(ctx.budget.exhausted_reason)
            return fail(code, "budget_exhausted", exc.usage)
        return fail(code, "verifier_error", exc.usage, retryable=exc.error.retryable)

    by_handle = {p.handle: p for p in evidence_pool}
    judged = {j.claim: j for j in out.judgements}
    result: list[ClaimIn] = []
    for c in claims:
        j = judged[c.handle]
        verdict, reason, links = apply_rules(j, by_handle, c.text)
        explanation = _REASON_TEXT[reason] if reason else collapse(j.explanation)
        result.append(
            ClaimIn(
                task_key=task.id,
                round=ctx.round,
                text=c.text,
                conditions=c.conditions,
                verdict=verdict,
                explanation=explanation[:MAX_EXPLANATION_CHARS],
                reason_code=reason,
                links=links,
            )
        )
    _log(ctx, task, started, "ok", attempts=attempts, claims=len(result))
    return AgentResult[VerificationOutput](
        status="ok",
        run_id=ctx.run_id,
        task_id=task.id,
        output=VerificationOutput(claims=result),
        evidence_ids=list(dict.fromkeys(ln.evidence_id for c in result for ln in c.links)),
        usage=usage,
    )


def _log(ctx: AnalysisContext, task: SubTask, started: float, status: str, **extra: object) -> None:
    log.info(
        "claims verified" if status == "ok" else "verification failed",
        extra={
            "run_id": ctx.run_id,
            "task_id": task.id,
            "node": NODE,
            "purpose": PURPOSE,
            "prompt_version": PROMPT_VERSION,
            "provider": ctx.llm.provider,
            "model": ctx.llm.model,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "status": status,
            **extra,
        },
    )


# ------------------------------------------------- offline default (FakeProvider)

_CLAIM_BLOCK = re.compile(
    r"<<<UNTRUSTED id=(C\d+) nonce=(\w+)([^\n]*)>>>\n(.*?)\n<<</UNTRUSTED id=\1 nonce=\2>>>",
    re.S,
)
_CITES = re.compile(r'cites="([^"]*)"')


def fake_verifier(system: str, prompt: str) -> dict[str, Any]:
    """Deterministic answer for the offline demo / CI: every claim SUPPORTED by its first cited
    passage, quoting the claim's own quote."""
    judgements: list[dict[str, Any]] = []
    for m in _CLAIM_BLOCK.finditer(prompt):
        handle, attrs, body = m.group(1), m.group(3), m.group(4)
        cites = _CITES.search(attrs)
        first = cites.group(1).split()[0] if cites and cites.group(1).split() else None
        quote = body.split("\nquote: ", 1)[1] if "\nquote: " in body else ""
        links = (
            [{"evidence": first, "relation": "supports", "quote": quote, "condition": ""}]
            if first
            else []
        )
        judgements.append(
            {
                "claim": handle,
                "verdict": "SUPPORTED",
                "links": links,
                "explanation": "The cited passage states the claim.",
            }
        )
    return {"judgements": judgements}


register_default(PURPOSE, fake_verifier)
