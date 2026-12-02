"""Public API contracts for runs (FR-01, UI-01, UI-02)."""

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import RunStatus, Usage


class RunLimits(BaseModel):
    """Per-run limits (OR-04). Defaults come from the SRS and can be lowered per request."""

    model_config = ConfigDict(extra="forbid")

    max_tasks: int = Field(default=6, ge=1, le=6)
    max_parallel: int = Field(default=3, ge=1, le=5)
    max_tool_calls: int = Field(default=30, ge=1, le=100)
    max_research_rounds: int = Field(default=2, ge=0, le=2)
    max_seconds: int = Field(default=300, ge=30, le=1800)
    max_tokens: int = Field(default=40_000, ge=1_000, le=200_000)
    max_cost_usd: Decimal = Field(default=Decimal("1.0"), gt=0, le=Decimal("5.0"))


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    topic: str = Field(min_length=3, max_length=500)
    language: Literal["tr", "en"] = "tr"
    scope: str | None = Field(default=None, max_length=1000)
    source_preferences: list[str] = Field(default_factory=list, max_length=10)
    limits: RunLimits = Field(default_factory=RunLimits)

    @field_validator("source_preferences")
    @classmethod
    def _clean_prefs(cls, v: list[str]) -> list[str]:
        cleaned = [p.strip() for p in v if p.strip()]
        if any(len(p) > 100 for p in cleaned):
            raise ValueError("each source preference must be at most 100 characters")
        return cleaned


class RunAccepted(BaseModel):
    run_id: UUID
    status: RunStatus


class TaskOut(BaseModel):
    id: str
    question: str
    status: str


class RunDetail(BaseModel):
    run_id: UUID
    topic: str
    language: str
    status: RunStatus
    limits: RunLimits
    usage: Usage
    progress: dict[str, int]
    tasks: list[TaskOut]
    partial_reason: str | None
    errors: list[dict[str, Any]]
    cancel_requested: bool
    created_at: datetime
    updated_at: datetime


class EventOut(BaseModel):
    seq: int
    event_type: str
    payload: dict[str, Any]
    created_at: datetime


class EventPage(BaseModel):
    run_id: UUID
    events: list[EventOut]
    next_after: int
    terminal: bool
