"""Claim and verdict contracts (SRS §05: EV-04, EV-05; §03 Verifier).

Flow: evidence of a sub-task → claim extractor (LLM, purpose "claims") → `ExtractedClaims` →
code validates citations → verifier (LLM, purpose "verifier") → `VerifierOutput` → code applies
deterministic checks → `ClaimIn` with a final `Verdict` → claim store.

The LLM never sees evidence UUIDs: prompts use short handles (E1, E2, ...) that code maps back.
A handle the prompt did not contain is a fabricated citation and is rejected (T-06).
"""

from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.textsafe import strip_unsafe

HANDLE_PATTERN = r"^[A-Z][0-9]{1,3}$"  # E12 (evidence), C3 (claim), S4 (source)


def _strip_unsafe_str(value: object) -> object:
    """Stored LLM text loses control/format characters before length checks (SEC-02)."""
    return strip_unsafe(value) if isinstance(value, str) else value


class Verdict(StrEnum):
    SUPPORTED = "SUPPORTED"  # a fetched passage states it (quote found verbatim)
    CONTRADICTED = "CONTRADICTED"  # evidence disagrees (EV-05: both sides kept with conditions)
    INSUFFICIENT = "INSUFFICIENT"  # evidence does not settle it (incl. snippet-only support)
    UNVERIFIED = "UNVERIFIED"  # citation invalid or verification did not run (budget, error)


class EvidenceRelation(StrEnum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    CONTEXT = "context"


# ------------------------------------------------------------ LLM output shapes


class ExtractedClaim(BaseModel):
    text: str = Field(description="One atomic factual statement, in the report language")
    evidence: list[str] = Field(description="Evidence handles (E1, E2...) that state it")
    quote: str = Field(description="Exact sentence or phrase copied from one cited passage")
    conditions: str = Field(
        description="Measurement conditions, version, setting or date the claim depends on; "
        "empty if none"
    )


class ExtractedClaims(BaseModel):
    claims: list[ExtractedClaim]
    followup_queries: list[str] = Field(
        description="0-2 web search queries that would fill gaps in this evidence"
    )


class VerifierLink(BaseModel):
    evidence: str = Field(description="Evidence handle, e.g. E3")
    relation: Literal["supports", "contradicts", "context"]
    quote: str = Field(description="Exact text copied from that passage")
    condition: str = Field(description="Condition/date under which this passage holds; or empty")


class VerifierJudgement(BaseModel):
    claim: str = Field(description="Claim handle, e.g. C2")
    verdict: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
    links: list[VerifierLink]
    explanation: str = Field(description="One or two sentences; no new facts")


class VerifierOutput(BaseModel):
    judgements: list[VerifierJudgement]


# ------------------------------------------------------------ what the store keeps


class ClaimEvidenceIn(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_id: UUID
    relation: EvidenceRelation
    quote: str = Field(max_length=1000)
    condition: str = Field(default="", max_length=300)

    _clean = field_validator("quote", "condition", mode="before")(_strip_unsafe_str)


class ClaimIn(BaseModel):
    task_key: str
    round: int = Field(ge=0)
    text: str = Field(min_length=3, max_length=1000)
    conditions: str = Field(default="", max_length=300)
    verdict: Verdict
    explanation: str = Field(default="", max_length=1000)
    reason_code: str | None = Field(
        default=None,
        max_length=64,
        description="Why code overrode/limited the verdict: citation_invalid, quote_not_found, "
        "snippet_only, budget_exhausted, verifier_error ...",
    )
    links: list[ClaimEvidenceIn] = Field(default_factory=list)

    _clean = field_validator("text", "conditions", "explanation", mode="before")(_strip_unsafe_str)


class ClaimRecord(ClaimIn):
    id: UUID
    run_id: UUID
    superseded: bool = False
    created_at: datetime


# ------------------------------------------------------------------- public API


class ClaimLinkOut(BaseModel):
    evidence_id: UUID
    source_id: UUID
    relation: EvidenceRelation
    quote: str
    condition: str


class ClaimOut(BaseModel):
    id: UUID
    task_key: str
    round: int
    text: str
    conditions: str
    verdict: Verdict
    explanation: str
    reason_code: str | None
    links: list[ClaimLinkOut]


class ClaimList(BaseModel):
    run_id: UUID
    items: list[ClaimOut]
