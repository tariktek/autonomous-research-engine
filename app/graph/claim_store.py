"""Claim and report persistence ports (EV-04, EV-05, FR-04) with in-memory reference
implementations. Postgres versions live in app/services/; the shared contract tests in
tests/unit/test_claim_store_contract.py pin the semantics:

- `add_claims` stores claims with their evidence links and returns records in input order. Every
  linked evidence id must belong to the same run (defence in depth against a citation pointing
  into another run) — otherwise ValueError and nothing is stored.
- `supersede_claims` marks claims of the given tasks from earlier rounds as superseded; a
  re-researched task is re-verified in the new round and only its newest claims are reported.
- `list_claims` returns the run's claims in insertion order (superseded ones only on request).
- `save_report` appends a new version (1, 2, ...); `latest_report` returns the highest version.
- Writes are fenced by the worker lease (LeaseLost).
"""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.store import LeaseLost
from app.schemas.claims import ClaimIn, ClaimRecord
from app.schemas.report import ReportDoc, ReportRecord


class ClaimStorePort(Protocol):
    async def add_claims(
        self, run_id: UUID, claims: list[ClaimIn], *, supersede_before_round: int | None = None
    ) -> list[ClaimRecord]:
        """Store all claims or none. With `supersede_before_round`, claims of the same task
        keys from earlier rounds are marked superseded in the same transaction, so a round that
        stops before storing anything never loses the earlier verified claims (L1)."""
        ...

    async def supersede_claims(self, run_id: UUID, task_keys: list[str], before_round: int) -> int:
        """Mark claims of `task_keys` with round < before_round as superseded; returns count."""
        ...

    async def list_claims(
        self, run_id: UUID, *, include_superseded: bool = False
    ) -> list[ClaimRecord]: ...


class ReportStorePort(Protocol):
    async def save_report(self, run_id: UUID, markdown: str, doc: ReportDoc) -> ReportRecord: ...

    async def latest_report(self, run_id: UUID) -> ReportRecord | None: ...


@dataclass
class InMemoryClaimStore:
    """`evidence` (optional) enables the same-run check on evidence links."""

    evidence: InMemoryEvidenceStore | None = None
    claims: list[ClaimRecord] = field(default_factory=list)
    reports: list[ReportRecord] = field(default_factory=list)
    lost: set[UUID] = field(default_factory=set)

    def _fence(self, run_id: UUID) -> None:
        if run_id in self.lost:
            raise LeaseLost(str(run_id))

    async def add_claims(
        self, run_id: UUID, claims: list[ClaimIn], *, supersede_before_round: int | None = None
    ) -> list[ClaimRecord]:
        self._fence(run_id)
        if self.evidence is not None:
            for c in claims:
                for link in c.links:
                    ev = self.evidence.evidence.get(link.evidence_id)
                    if ev is None or ev.run_id != run_id:
                        raise ValueError("claim links evidence outside this run")
        now = datetime.now(UTC)
        records = [
            ClaimRecord(**c.model_dump(), id=uuid.uuid4(), run_id=run_id, created_at=now)
            for c in claims
        ]
        if supersede_before_round is not None:
            await self.supersede_claims(
                run_id, sorted({c.task_key for c in claims}), supersede_before_round
            )
        self.claims.extend(records)
        return records

    async def supersede_claims(self, run_id: UUID, task_keys: list[str], before_round: int) -> int:
        self._fence(run_id)
        keys = set(task_keys)
        count = 0
        for i, c in enumerate(self.claims):
            if (
                c.run_id == run_id
                and c.task_key in keys
                and c.round < before_round
                and not c.superseded
            ):
                self.claims[i] = c.model_copy(update={"superseded": True})
                count += 1
        return count

    async def list_claims(
        self, run_id: UUID, *, include_superseded: bool = False
    ) -> list[ClaimRecord]:
        return [
            c
            for c in self.claims
            if c.run_id == run_id and (include_superseded or not c.superseded)
        ]

    async def save_report(self, run_id: UUID, markdown: str, doc: ReportDoc) -> ReportRecord:
        self._fence(run_id)
        version = 1 + sum(1 for r in self.reports if r.run_id == run_id)
        rec = ReportRecord(
            id=uuid.uuid4(),
            run_id=run_id,
            version=version,
            markdown=markdown,
            doc=doc,
            created_at=datetime.now(UTC),
        )
        self.reports.append(rec)
        return rec

    async def latest_report(self, run_id: UUID) -> ReportRecord | None:
        mine = [r for r in self.reports if r.run_id == run_id]
        return max(mine, key=lambda r: r.version) if mine else None
