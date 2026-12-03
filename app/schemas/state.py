"""RunState carried through the LangGraph graph and persisted in checkpoints (SRS §04)."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.common import ErrorInfo, RunStatus, TaskStatus, Usage
from app.schemas.plan import ResearchPlan
from app.schemas.runs import RunLimits


class RunState(BaseModel):
    run_id: UUID
    owner_id: str
    topic: str
    language: str
    scope: str | None = None
    source_preferences: list[str] = Field(default_factory=list)
    limits: RunLimits

    status: RunStatus = RunStatus.PLANNING
    plan: ResearchPlan | None = None
    task_status: dict[str, TaskStatus] = Field(default_factory=dict)
    source_ids: list[UUID] = Field(default_factory=list)
    evidence_ids: list[UUID] = Field(default_factory=list)
    claim_ids: list[UUID] = Field(default_factory=list)
    round: int = 0  # research round: 0 = plan queries, 1..max_research_rounds = follow-ups
    # Set by the verifier when it sends work back (VERIFYING → RESEARCHING): sub-task id →
    # follow-up search queries for the next round. Empty on round 0.
    research_targets: dict[str, list[str]] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    errors: list[ErrorInfo] = Field(default_factory=list)
    report_id: UUID | None = None
    partial_reason: str | None = None
    started_at: datetime | None = None
