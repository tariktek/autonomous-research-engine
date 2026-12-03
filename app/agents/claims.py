"""Claim extractor (EV-04, T-06; LLM purpose "claims"). Tool permission: evidence read + LLM.

One call per sub-task: the task's selected passages (handles E1..En inside nonce-framed
untrusted blocks) → `ExtractedClaims`. Code then enforces what the model may not decide:

- A cited handle that was not in the prompt is a fabricated citation: the answer is rejected and
  retried with feedback; after the retries the task yields no claims and an error (T-06).
- Claims beyond `max_claims_per_task` are dropped.
- A claim whose `quote` is not found in any of its cited passages is kept as UNVERIFIED
  (`quote_not_found`) without evidence links and is not sent to the verifier.
- follow-up queries: at most 2, 3..200 characters, no URLs.
"""

import logging
import re
import time
from typing import Any

from pydantic import BaseModel

from app.agents.analysis_common import (
    MAX_CONDITION_CHARS,
    MAX_QUOTE_CHARS,
    MAX_TEXT_CHARS,
    NODE,
    AnalysisContext,
    Passage,
    clean_followups,
    collapse,
    evidence_section,
    quote_in,
    safe_code,
    select_passages,
    show_handle,
)
from app.agents.structured import StructuredCallError, call_structured
from app.agents.untrusted import UNTRUSTED_RULES, new_nonce, wrap
from app.graph.llm_budget import BudgetExhausted
from app.llm.fake import register_default
from app.schemas.agent import AgentResult
from app.schemas.claims import ClaimIn, ExtractedClaims, Verdict
from app.schemas.common import ErrorInfo, Usage
from app.schemas.evidence import EvidenceRecord
from app.schemas.plan import SubTask

log = logging.getLogger(__name__)

PROMPT_VERSION = "claims-v2"
PURPOSE = "claims"

SYSTEM = """\
You extract factual claims from web evidence for a cited technical research report.

Rules:
- Use only the evidence passages in the prompt. Each passage has a handle (E1, E2, ...), the
  extraction method and the publication date ("unknown" if not known).
- Return at most {max_claims} claims that help answer the sub-task question. Each claim is one
  atomic factual statement written in the report language ({language}). Prefer numbers with
  their units and the conditions they were measured under.
- evidence: the handles of the passages that state the claim. Use only handles that appear in
  the prompt; never invent handles, sources or URLs.
- quote: copy one exact sentence or clause (at least four words, containing the claim's
  numbers) from one cited passage, character for character, in the passage's own language. Do
  not paraphrase or shorten words.
- conditions: the measurement conditions, versions, settings or dates the claim depends on;
  empty if none.
- Passages with method="snippet" are search-engine summaries, not the source itself; prefer
  claims stated in fetched passages.
- followup_queries: 0-2 short web search queries that would fill what the passages leave
  unanswered for this sub-task. No URLs.
- Do not add knowledge that is not in the passages.

{untrusted_rules}"""


class CandidateClaim(BaseModel):
    """A claim whose citations and quote passed the code checks; goes to the verifier."""

    handle: str  # C1, C2 ... (verifier prompt)
    text: str
    conditions: str
    quote: str
    evidence: list[str]  # E handles, all known


class ExtractionOutput(BaseModel):
    passages: list[Passage]  # the pool shown to the model (verifier reuses it)
    candidates: list[CandidateClaim]
    unverified: list[ClaimIn]  # kept for the record, never sent to the verifier
    followup_queries: list[str]


def build_prompt(task: SubTask, passages: list[Passage], nonce: str, max_claims: int) -> str:
    handles = ", ".join(p.handle for p in passages)
    return (
        "Sub-task question:\n"
        f"{wrap('TASK', task.question, nonce)}\n\n"
        f"Evidence passages ({handles}):\n"
        f"{evidence_section(passages, nonce)}\n\n"
        f"Return at most {max_claims} claims citing only {handles}."
    )


def _validator(passages: list[Passage], cap: int) -> Any:
    known = {p.handle for p in passages}
    allowed = ", ".join(p.handle for p in passages)

    def validate(out: ExtractedClaims) -> ExtractedClaims:
        for i, c in enumerate(out.claims[:cap], start=1):
            if not c.evidence:
                raise ValueError(f"claim {i} cites no evidence handle")
            for h in c.evidence:
                if h not in known:
                    raise ValueError(
                        f"claim {i} cites {show_handle(h)}, which is not in the prompt "
                        f"(fabricated citation). Cite only: {allowed}"
                    )
            if not 3 <= len(collapse(c.text)) <= MAX_TEXT_CHARS:
                raise ValueError(f"claim {i}: text must be 3..{MAX_TEXT_CHARS} characters")
            if not c.quote.strip() or len(c.quote) > MAX_QUOTE_CHARS:
                raise ValueError(f"claim {i}: quote must be 1..{MAX_QUOTE_CHARS} characters")
        return out

    return validate


async def extract_claims(
    task: SubTask, evidence: list[EvidenceRecord], ctx: AnalysisContext
) -> AgentResult[ExtractionOutput]:
    """`evidence`: the task's evidence rows, newest research round first."""
    cfg = ctx.config
    passages = select_passages(evidence, cfg.passages_per_task)
    empty = ExtractionOutput(passages=passages, candidates=[], unverified=[], followup_queries=[])

    def fail(code: str, usage: Usage, *, retryable: bool = False) -> AgentResult[ExtractionOutput]:
        return AgentResult[ExtractionOutput](
            status="error",
            run_id=ctx.run_id,
            task_id=task.id,
            output=empty,
            usage=usage,
            errors=[
                ErrorInfo(
                    code=code,
                    message=f"claim extraction failed: {code}",
                    node=NODE,
                    retryable=retryable,
                )
            ],
        )

    if not passages:
        return AgentResult[ExtractionOutput](
            status="ok", run_id=ctx.run_id, task_id=task.id, output=empty
        )
    if (stop := await ctx.gate.check()) is not None:
        return fail(stop.value, Usage())

    nonce = new_nonce()
    started = time.monotonic()
    try:
        out, usage, attempts = await call_structured(
            ctx.llm,
            system=SYSTEM.format(
                max_claims=cfg.max_claims_per_task,
                language=ctx.language,
                untrusted_rules=UNTRUSTED_RULES,
            ),
            prompt=build_prompt(task, passages, nonce, cfg.max_claims_per_task),
            output_type=ExtractedClaims,
            purpose=PURPOSE,
            validate=_validator(passages, cfg.max_claims_per_task),
            retries=ctx.retries,
            budget=ctx.budget,
            max_tokens=cfg.claims_max_output_tokens,
        )
    except StructuredCallError as exc:
        if isinstance(exc.error, BudgetExhausted):
            ctx.gate.halt_budget(ctx.budget.exhausted_reason)
        code = safe_code(exc.error.code)
        _log(ctx, task, started, "error", attempts=exc.attempts, error_code=code)
        return fail(code, exc.usage, retryable=exc.error.retryable)

    result = _check_claims(task, out, passages, ctx)
    _log(
        ctx,
        task,
        started,
        "ok",
        attempts=attempts,
        claims=len(result.candidates),
        unverified=len(result.unverified),
    )
    return AgentResult[ExtractionOutput](
        status="ok",
        run_id=ctx.run_id,
        task_id=task.id,
        output=result,
        evidence_ids=[p.evidence_id for p in passages],
        usage=usage,
    )


def _check_claims(
    task: SubTask, out: ExtractedClaims, passages: list[Passage], ctx: AnalysisContext
) -> ExtractionOutput:
    by_handle = {p.handle: p for p in passages}
    candidates: list[CandidateClaim] = []
    unverified: list[ClaimIn] = []
    for c in out.claims[: ctx.config.max_claims_per_task]:
        cited = list(dict.fromkeys(c.evidence))
        text = collapse(c.text)
        conditions = collapse(c.conditions)[:MAX_CONDITION_CHARS]
        if any(quote_in(c.quote, by_handle[h].record.passage) for h in cited):
            candidates.append(
                CandidateClaim(
                    handle=f"C{len(candidates) + 1}",
                    text=text,
                    conditions=conditions,
                    quote=c.quote.strip(),
                    evidence=cited,
                )
            )
        else:
            unverified.append(
                ClaimIn(
                    task_key=task.id,
                    round=ctx.round,
                    text=text,
                    conditions=conditions,
                    verdict=Verdict.UNVERIFIED,
                    explanation="The quoted text was not found in the cited passages.",
                    reason_code="quote_not_found",
                )
            )
    return ExtractionOutput(
        passages=passages,
        candidates=candidates,
        unverified=unverified,
        followup_queries=clean_followups(out.followup_queries),
    )


def _log(ctx: AnalysisContext, task: SubTask, started: float, status: str, **extra: object) -> None:
    log.info(
        "claims extracted" if status == "ok" else "claim extraction failed",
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

_BLOCK = re.compile(
    r"<<<UNTRUSTED id=(E\d+) nonce=(\w+)([^\n]*)>>>\n(.*?)\n<<</UNTRUSTED id=\1 nonce=\2>>>",
    re.S,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_WITH_UNIT = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|[A-Za-z]+\b)")
_FAKE_MAX_CLAIMS = 3


def _fake_sentence(text: str) -> str | None:
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
    usable = [s for s in sentences if len(s.split()) >= 3]
    chosen = next((s for s in usable if _NUMBER_WITH_UNIT.search(s)), None)
    if chosen is None and usable:
        chosen = usable[0]
    if chosen is None:
        return None
    if len(chosen) > 300:
        head = chosen[:300]
        chosen = head[: head.rfind(" ")] if " " in head else head
    return chosen


def fake_claims(system: str, prompt: str) -> dict[str, Any]:
    """Deterministic answer for the offline demo / CI: one claim per fetched passage (its first
    sentence with a number and unit, else its first sentence), quoted verbatim."""
    claims: list[dict[str, Any]] = []
    for m in _BLOCK.finditer(prompt):
        handle, attrs, body = m.group(1), m.group(3), m.group(4)
        if 'method="snippet"' in attrs:
            continue
        sentence = _fake_sentence(body)
        if sentence is None:
            continue
        claims.append({"text": sentence, "evidence": [handle], "quote": sentence, "conditions": ""})
        if len(claims) == _FAKE_MAX_CLAIMS:
            break
    return {"claims": claims, "followup_queries": []}


register_default(PURPOSE, fake_claims)
