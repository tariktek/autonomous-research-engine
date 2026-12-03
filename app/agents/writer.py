"""Writer agent (FR-04, T-06, SEC-02): verified claims → report draft (`WriterOutput`).

Tool permission: LLM only, reading claims the graph hands it (evidence read happens in the node).
The model sees claims under short handles C1..Cn with their verdicts; claim text and conditions
were derived from web content, so they are framed as untrusted data. The prompt contains no
URLs, ids or source titles, and the model never writes a source number or bibliography: the
report builder maps handles → evidence → sources from the database.

Citation gate (`check_writer_output`, run as the `validate` step of `call_structured`, so a
rejected draft is retried with the problems as feedback, at most `retries` times):
- every [C#] in the summary / statements and every handle in a `claims` list exists;
- only [C#] citations: no [S#], [E#] or other bracketed labels, no URLs or "www." addresses;
- each finding cites ≥1 claim both in its `claims` list and inline, and only SUPPORTED claims;
- each conflict cites ≥1 CONTRADICTED claim and otherwise only SUPPORTED ones;
- the summary cites only SUPPORTED / CONTRADICTED claims and at least one claim whenever a
  SUPPORTED claim exists; open questions and limitations cite nothing;
- no pseudo-citations that could pass for ours: [1], [2-4], (S2), (source 3);
- numbers must come from the claims (Sprint 3 security review M2): every number in a summary
  sentence must occur in the claims that sentence cites, every number in a finding / conflict in
  that item's claims, and numbers in open questions / limitations in some claim. Numbers from
  the topic, scope and sub-questions are always allowed; digits inside identifiers (ESP32-S3)
  and years are exempt (see `analysis_common.numbers`);
- length caps (summary 1500, statement 600, list items 400 chars; at most 10 open questions
  and 10 limitations).
"""

# Turkish report text contains the dotless i on purpose.
# ruff: noqa: RUF001

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.agents.analysis_common import numbers
from app.agents.report_builder import (
    CITE_GROUP,
    HANDLE_LIKE,
    ClaimView,
    inline_handles,
    normalize_handle,
)
from app.agents.structured import StructuredCallError, call_structured
from app.agents.untrusted import UNTRUSTED_RULES, new_nonce, wrap
from app.graph.llm_budget import LLMBudget
from app.llm.base import LLMAdapter, LLMOutputInvalid
from app.llm.fake import register_default
from app.schemas.agent import AgentResult
from app.schemas.claims import EvidenceRelation, Verdict
from app.schemas.common import ErrorInfo
from app.schemas.report import WriterFinding, WriterOutput
from app.schemas.state import RunState

PROMPT_VERSION = "writer-v2"
PURPOSE = "writer"
NODE = "writer"

MAX_SUMMARY_CHARS = 1500
MAX_STATEMENT_CHARS = 600
MAX_ITEM_CHARS = 400
MAX_LIST_ITEMS = 10
MAX_CLAIM_CHARS_IN_PROMPT = 600
MAX_CONDITION_CHARS_IN_PROMPT = 200
_MAX_PROBLEMS = 8

GATE_FAILED_REASON = "writer output failed citation check"
OUTPUT_INVALID_REASON = "writer output invalid"
MODEL_ERROR_REASON = "writer model error"

_URL = re.compile(r"(?i)(://|\bwww\.|\bhttps?:)")
_CITABLE_IN_SUMMARY = frozenset({Verdict.SUPPORTED, Verdict.CONTRADICTED})
# Numbered references that a reader could mistake for real citations.
_PSEUDO_CITE = re.compile(
    r"\[\s*\d{1,3}(?:\s*[-,;\u2013]\s*\d{1,3})*\s*\]"
    r"|\(\s*(?:[SCE]|source|kaynak|ref)\s*[-#:.]?\s*\d{1,3}\s*\)",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

SYSTEM = (
    """\
You are the writing component of a research system that produces cited technical reports.
You receive verified claims under handles C1, C2, ... Each claim has a verdict computed by code:
SUPPORTED (a stored source passage states it), CONTRADICTED (sources disagree),
INSUFFICIENT or UNVERIFIED (the evidence does not settle it).

Write a report draft from these claims only.
Rules:
- Cite claims only as [C1] or [C1, C2]. Never write URLs, web addresses, source names, source
  numbers such as [S1], or any other bracketed label. Sources are added later by code.
- Findings: one or more statements built only from SUPPORTED claims. Each finding lists its
  claim handles in "claims" and cites at least one of them inline as [C#].
- Conflicts: where sources disagree. Each conflict cites at least one CONTRADICTED claim and
  states the conditions under which each side holds; it may also cite SUPPORTED claims.
- Executive summary: 3-6 sentences; every factual sentence cites SUPPORTED or CONTRADICTED
  claims as [C#].
- INSUFFICIENT and UNVERIFIED claims are never stated as facts: mention what remains unknown in
  "open_questions", without citations.
- Limitations: caveats about coverage, dates or source quality, without citations.
- Add no facts, numbers or names that are not in the claims. Every number in a summary
  sentence must appear in the claims that sentence cites; every number in a finding or conflict
  in the claims it cites; open questions and limitations may only repeat numbers from claims.
  Do not count claims or sources in the text. Never use numbered references like [1] or (S2).
- Lengths: summary at most 1500 characters, each statement at most 600, each list item at
  most 400; at most 10 open questions and 10 limitations.
- Write in the requested report language.
"""
    + UNTRUSTED_RULES
)


@dataclass(frozen=True)
class WriterClaim:
    """What the Writer may see of one claim (no ids, URLs or titles)."""

    handle: str
    verdict: Verdict
    text: str
    conditions: str
    sides: tuple[tuple[EvidenceRelation, str], ...] = ()  # (relation, condition) per link

    @classmethod
    def from_view(cls, view: ClaimView) -> "WriterClaim":
        sides = tuple(
            (link.relation, link.condition)
            for link in view.links
            if view.verdict == Verdict.CONTRADICTED and link.condition.strip()
        )
        return cls(view.handle, view.verdict, view.claim.text, view.claim.conditions, sides)


def build_prompt(state: RunState, claims: Sequence[WriterClaim], nonce: str) -> str:
    lang = "tr" if state.language == "tr" else "en"
    lines = [
        f"Topic: {state.topic}",
        f"Report language: {lang}",
        f"Scope: {state.scope or 'not specified'}",
    ]
    if state.plan is not None:
        lines.append("Sub-questions:")
        lines += [f"- {t.id}: {t.question}" for t in state.plan.subtasks]
    lines += ["", f"Claims ({len(claims)}):"]
    for c in claims:
        lines.append(f"{c.handle} verdict={c.verdict.value}")
        lines.append(
            wrap(c.handle, c.text[:MAX_CLAIM_CHARS_IN_PROMPT], nonce, verdict=c.verdict.value)
        )
        if c.conditions.strip():
            lines.append(
                wrap(f"{c.handle}-cond", c.conditions[:MAX_CONDITION_CHARS_IN_PROMPT], nonce)
            )
        for j, (relation, condition) in enumerate(c.sides, 1):
            lines.append(
                wrap(
                    f"{c.handle}-side{j}",
                    condition[:MAX_CONDITION_CHARS_IN_PROMPT],
                    nonce,
                    relation=relation.value,
                )
            )
    lines += [
        "",
        "Return the report draft. Cite only the handles listed above.",
    ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ citation gate


def _scan(
    where: str,
    text: str,
    cap: int,
    verdicts: Mapping[str, Verdict],
    problems: list[str],
    *,
    allow_cites: bool,
) -> list[str]:
    if len(text) > cap:
        problems.append(f"{where}: longer than {cap} characters")
    if _URL.search(text):
        problems.append(f"{where}: contains a URL or web address")
    if HANDLE_LIKE.search(CITE_GROUP.sub(" ", text)):
        problems.append(f"{where}: cite only claim handles like [C1]; no [S#], [E#] or labels")
    if _PSEUDO_CITE.search(text):
        problems.append(f"{where}: no numbered references like [1] or (S2); cite as [C1]")
    handles = inline_handles(text)
    if handles and not allow_cites:
        problems.append(f"{where}: must not cite claims")
    unknown = sorted({h for h in handles if h not in verdicts})
    if unknown:
        problems.append(f"{where}: unknown claim handle(s) {', '.join(unknown)}")
    return [h for h in handles if h in verdicts]


def claim_facts(claims: Iterable[WriterClaim]) -> dict[str, str]:
    """Text the gate may take numbers from, per handle: claim text, conditions, side conditions."""
    return {
        c.handle: " ".join([c.text, c.conditions, *(cond for _, cond in c.sides)]) for c in claims
    }


def _unbacked(text: str, handles: Iterable[str], facts: Mapping[str, str], extra: set[str]) -> str:
    allowed = set(extra)
    for h in handles:
        allowed |= numbers(facts.get(h, ""))
    bad = sorted(numbers(CITE_GROUP.sub(" ", text)) - allowed)
    return ", ".join(bad[:5])


def _check_item(
    where: str,
    item: WriterFinding,
    verdicts: Mapping[str, Verdict],
    problems: list[str],
    *,
    conflict: bool,
    facts: Mapping[str, str],
    context_numbers: set[str],
) -> None:
    if not item.statement.strip():
        problems.append(f"{where}: empty statement")
    inline = _scan(where, item.statement, MAX_STATEMENT_CHARS, verdicts, problems, allow_cites=True)
    listed: list[str] = []
    for raw in item.claims:
        h = normalize_handle(raw)
        if h not in verdicts:
            problems.append(f"{where}: unknown claim handle {h[:12]!r} in claims")
        else:
            listed.append(h)
    if not set(inline) & set(listed):
        problems.append(f"{where}: cite at least one of its listed claims inline as [C#]")
    used = {*inline, *listed}
    bad_numbers = _unbacked(item.statement, used, facts, context_numbers)
    if bad_numbers:
        problems.append(f"{where}: numbers not found in its cited claims: {bad_numbers}")
    if conflict:
        if not any(verdicts[h] == Verdict.CONTRADICTED for h in used):
            problems.append(f"{where}: a conflict must cite at least one CONTRADICTED claim")
        bad = sorted(h for h in used if verdicts[h] not in _CITABLE_IN_SUMMARY)
        if bad:
            problems.append(
                f"{where}: conflicts may cite only CONTRADICTED or SUPPORTED claims, "
                f"not {', '.join(bad)}"
            )
    else:
        bad = sorted(h for h in used if verdicts[h] != Verdict.SUPPORTED)
        if bad:
            problems.append(
                f"{where}: findings may cite only SUPPORTED claims, not {', '.join(bad)}"
            )


def check_writer_output(
    out: WriterOutput, claims: Sequence[WriterClaim], *, context: str = ""
) -> WriterOutput:
    """The citation gate (FR-04, T-06). `context` is trusted text whose numbers are always
    allowed (topic, scope, sub-questions). Raises ValueError listing the problems."""
    verdicts = {c.handle: c.verdict for c in claims}
    facts = claim_facts(claims)
    context_numbers = numbers(context)
    problems: list[str] = []
    if not out.executive_summary.strip():
        problems.append("executive_summary: empty")
    summary = _scan(
        "executive_summary",
        out.executive_summary,
        MAX_SUMMARY_CHARS,
        verdicts,
        problems,
        allow_cites=True,
    )
    bad = sorted({h for h in summary if verdicts[h] not in _CITABLE_IN_SUMMARY})
    if bad:
        problems.append(
            f"executive_summary: cite only SUPPORTED or CONTRADICTED claims, not {', '.join(bad)}"
        )
    if not summary and any(v == Verdict.SUPPORTED for v in verdicts.values()):
        problems.append("executive_summary: cite at least one SUPPORTED claim as [C#]")
    for i, sentence in enumerate(_SENTENCE_END.split(out.executive_summary.strip()), 1):
        bad_numbers = _unbacked(sentence, inline_handles(sentence), facts, context_numbers)
        if bad_numbers:
            problems.append(
                f"executive_summary sentence {i}: numbers not found in the claims it cites: "
                f"{bad_numbers}"
            )
    for i, f in enumerate(out.findings, 1):
        _check_item(
            f"findings[{i}]",
            f,
            verdicts,
            problems,
            conflict=False,
            facts=facts,
            context_numbers=context_numbers,
        )
    for i, f in enumerate(out.conflicts, 1):
        _check_item(
            f"conflicts[{i}]",
            f,
            verdicts,
            problems,
            conflict=True,
            facts=facts,
            context_numbers=context_numbers,
        )
    for name, items in (("open_questions", out.open_questions), ("limitations", out.limitations)):
        if len(items) > MAX_LIST_ITEMS:
            problems.append(f"{name}: at most {MAX_LIST_ITEMS} items")
        for i, text in enumerate(items, 1):
            _scan(f"{name}[{i}]", text, MAX_ITEM_CHARS, verdicts, problems, allow_cites=False)
            bad_numbers = _unbacked(text, facts, facts, context_numbers)
            if bad_numbers:
                problems.append(f"{name}[{i}]: numbers not found in any claim: {bad_numbers}")
    if problems:
        more = len(problems) - _MAX_PROBLEMS
        msg = "; ".join(problems[:_MAX_PROBLEMS]) + (f"; and {more} more" if more > 0 else "")
        raise ValueError(f"citation check failed: {msg}")
    return out


# ------------------------------------------------------------------ the agent


def failure_reason(errors: Sequence[ErrorInfo]) -> str:
    """Partial reason for a draft that could not be used (fixed phrases + our budget text)."""
    if not errors:
        return MODEL_ERROR_REASON
    err = errors[0]
    if err.code == "budget_exhausted":
        return err.message
    if err.code == "citation_check_failed":
        return GATE_FAILED_REASON
    if err.code == "output_invalid":
        return OUTPUT_INVALID_REASON
    return MODEL_ERROR_REASON


def trusted_context(state: RunState) -> str:
    """The user's own words and the plan: numbers in them may appear without a citation."""
    parts = [state.topic, state.scope or ""]
    if state.plan is not None:
        parts += [t.question for t in state.plan.subtasks]
    return " ".join(parts)


async def write_draft(
    llm: LLMAdapter,
    state: RunState,
    claims: Sequence[WriterClaim],
    *,
    budget: LLMBudget,
    max_tokens: int,
    retries: int,
) -> AgentResult[WriterOutput]:
    """One structured Writer call with the citation gate. Errors carry fixed messages only
    (code: budget_exhausted | citation_check_failed | output_invalid | provider code)."""
    context = trusted_context(state)
    nonce = new_nonce()
    try:
        out, usage, _ = await call_structured(
            llm,
            system=SYSTEM,
            prompt=build_prompt(state, claims, nonce),
            output_type=WriterOutput,
            purpose=PURPOSE,
            validate=lambda o: check_writer_output(o, claims, context=context),
            retries=retries,
            budget=budget,
            max_tokens=max_tokens,
        )
    except StructuredCallError as exc:
        code = exc.error.code
        if code == "budget_exhausted":
            error = ErrorInfo(code=code, message=exc.error.message[:200], node=NODE)
        elif code == "domain_validation":
            error = ErrorInfo(code="citation_check_failed", message=GATE_FAILED_REASON, node=NODE)
        elif isinstance(exc.error, LLMOutputInvalid):
            error = ErrorInfo(code="output_invalid", message=OUTPUT_INVALID_REASON, node=NODE)
        else:
            error = ErrorInfo(
                code=code[:64],
                message=MODEL_ERROR_REASON,
                node=NODE,
                retryable=exc.error.retryable,
            )
        return AgentResult[WriterOutput](
            status="error", run_id=state.run_id, usage=exc.usage, errors=[error]
        )
    return AgentResult[WriterOutput](status="ok", run_id=state.run_id, output=out, usage=usage)


# ------------------------------------------------------------------ offline fake answer

_FAKE_CLAIM = re.compile(
    r'<<<UNTRUSTED id=(C\d{1,3}) nonce=([0-9a-f]+) verdict="([A-Z]+)">>>\n(.*?)\n'
    r"<<</UNTRUSTED id=\1 nonce=\2>>>",
    re.DOTALL,
)
_FAKE_LANG = re.compile(r"^Report language: (tr|en)$", re.MULTILINE)


def fake_writer(system: str, prompt: str) -> dict[str, Any]:
    """Deterministic FakeProvider answer that passes the citation gate."""
    lang_m = _FAKE_LANG.search(prompt)
    tr = lang_m is not None and lang_m.group(1) == "tr"
    claims = [(h, v, " ".join(t.split()).rstrip(".")) for h, _, v, t in _FAKE_CLAIM.findall(prompt)]
    text = {h: t for h, _, t in claims}
    supported = [h for h, v, _ in claims if v == Verdict.SUPPORTED.value]
    contradicted = [h for h, v, _ in claims if v == Verdict.CONTRADICTED.value]
    unsettled = [h for h, v, _ in claims if v not in (Verdict.SUPPORTED, Verdict.CONTRADICTED)]
    if supported:
        cites = ", ".join(supported[:3])
        summary = (
            f"Toplanan kanıtlar şu iddiaları destekliyor [{cites}]."
            if tr
            else f"The collected evidence supports these claims [{cites}]."
        )
    else:
        summary = (
            "Toplanan kanıtlar hiçbir iddiayı tek başına desteklemiyor."
            if tr
            else "The collected evidence does not support any claim on its own."
        )
    findings = [
        {
            # Restates the claim; handles appear only as [C#] citations.
            "statement": f"{text[h]} [{h}].",
            "claims": [h],
        }
        for h in supported
    ]
    conflicts = [
        {
            "statement": (
                f"Kaynaklar ayrışıyor: {text[h]} [{h}]."
                if tr
                else f"Sources disagree: {text[h]} [{h}]."
            ),
            "claims": [h],
        }
        for h in contradicted
    ]
    open_questions = (
        [
            "Bazı iddialar kanıtlarla netleşmedi."
            if tr
            else "Some claims could not be settled by the evidence."
        ]
        if unsettled
        else []
    )
    return {
        "executive_summary": summary,
        "findings": findings,
        "conflicts": conflicts,
        "open_questions": open_questions,
        "limitations": [
            "Çevrimdışı sahte yazar tarafından üretildi."
            if tr
            else "Drafted by the offline fake writer."
        ],
    }


register_default(PURPOSE, fake_writer)
