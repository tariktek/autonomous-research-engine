"""Report contracts (SRS §06 report format, FR-04, UI-03, UI-04).

The Writer LLM (purpose "writer") returns `WriterOutput`, which may only reference claim handles
(C1, C2, ...). Code runs the citation gate, maps claims → evidence → sources, numbers the sources
([S1], [S2], ...) and builds both renderings from the database: the model never writes a URL,
a source number or the bibliography.

Report sections (fixed order): 1 executive summary, 2 question and scope, 3 method and source
selection, 4 findings, 5 conflicts / open questions, 6 limitations, 7 bibliography,
8 cost and run statistics.
"""

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.claims import Verdict
from app.schemas.common import Usage
from app.schemas.evidence import SourceKind, SourceStatus

# ------------------------------------------------------------ LLM output shape


class WriterFinding(BaseModel):
    statement: str = Field(description="Finding in the report language; cite as [C1], [C2]")
    claims: list[str] = Field(description="Claim handles this finding rests on")


class WriterOutput(BaseModel):
    executive_summary: str = Field(description="3-6 sentences; every factual sentence cites [C#]")
    findings: list[WriterFinding]
    conflicts: list[WriterFinding] = Field(
        description="Disagreements: cite the CONTRADICTED claims and state each side's conditions"
    )
    open_questions: list[str] = Field(description="What the evidence could not settle")
    limitations: list[str] = Field(description="Caveats about sources, dates or coverage")


# ------------------------------------------------------------ structured report


class Citation(BaseModel):
    """[S#] → one source and the evidence passages used from it (UI-04)."""

    label: str = Field(pattern=r"^S[0-9]{1,3}$")
    source_id: UUID
    url: str
    title: str | None
    kind: SourceKind
    status: SourceStatus
    published_at: datetime | None
    date_reason: str
    retrieved_at: datetime
    evidence_ids: list[UUID]


class ReportFinding(BaseModel):
    text: str  # rendered: claim handles replaced by [S#] labels
    claim_ids: list[UUID]
    citations: list[str]  # S labels in order of appearance


class ReportClaimRef(BaseModel):
    claim_id: UUID
    text: str
    verdict: Verdict
    conditions: str
    citations: list[str]


class ReportStats(BaseModel):
    usage: Usage
    cost_usd: Decimal
    duration_seconds: float | None
    research_rounds: int
    tasks: int
    sources: int
    evidence: int
    claims_by_verdict: dict[str, int]
    model: str | None
    provider: str | None


class ReportDoc(BaseModel):
    run_id: UUID
    language: Literal["tr", "en"]
    topic: str
    scope: str | None
    mode: Literal["llm", "deterministic"]  # deterministic = no Writer LLM (budget/gate fallback)
    complete: bool  # False when the run ends PARTIAL
    partial_reason: str | None
    executive_summary: str
    question_and_scope: list[str]  # sub-questions of the plan
    method: list[str]
    findings: list[ReportFinding]
    conflicts: list[ReportFinding]
    unresolved: list[ReportClaimRef]  # INSUFFICIENT / UNVERIFIED claims, shown as such
    open_questions: list[str]
    limitations: list[str]
    bibliography: list[Citation]
    stats: ReportStats
    generated_at: datetime


class ReportRecord(BaseModel):
    id: UUID
    run_id: UUID
    version: int
    markdown: str
    doc: ReportDoc
    created_at: datetime


class ReportOut(BaseModel):
    report_id: UUID
    run_id: UUID
    version: int
    created_at: datetime
    markdown: str
    report: ReportDoc
