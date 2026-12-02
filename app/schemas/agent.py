"""Shared agent contract (SRS §03 "Ortak sözleşme")."""

from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from app.schemas.common import SCHEMA_VERSION, ErrorInfo, Usage


class AgentResult[T: BaseModel](BaseModel):
    """What every agent returns. Agents never mutate run state directly; the graph applies
    `output` as a validated delta."""

    status: Literal["ok", "error"]
    run_id: UUID
    task_id: str | None = None
    output: T | None = None
    evidence_ids: list[UUID] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    errors: list[ErrorInfo] = Field(default_factory=list)
    trace_id: UUID = Field(default_factory=uuid4)
    schema_version: str = SCHEMA_VERSION
