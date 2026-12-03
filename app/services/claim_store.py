"""Postgres implementation of ClaimStorePort + ReportStorePort (EV-04, EV-05, FR-04).

Semantics mirror `app.graph.claim_store.InMemoryClaimStore` (pinned by
tests/unit/test_claim_store_contract.py). Every write runs in one transaction fenced by the
worker lease (`repo.hold_lease`: the run row is held FOR SHARE until commit) and raises
`LeaseLost` when another worker owns the run.

- `add_claims` is all-or-nothing: every linked evidence id is checked against the run with a
  single query before anything is inserted (ValueError otherwise).
- `save_report` takes a per-run advisory lock before reading `max(version)`, so concurrent
  saves get consecutive versions.
"""

import uuid
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import repository as repo
from app.db.models import Claim, ClaimEvidence, Evidence, Report
from app.graph.store import LeaseLost
from app.schemas.claims import ClaimEvidenceIn, ClaimIn, ClaimRecord, EvidenceRelation, Verdict
from app.schemas.report import ReportDoc, ReportRecord


def claim_record(row: Claim, links: list[ClaimEvidence]) -> ClaimRecord:
    return ClaimRecord(
        id=row.id,
        run_id=row.run_id,
        task_key=row.task_key,
        round=row.round,
        text=row.text,
        conditions=row.conditions,
        verdict=Verdict(row.verdict),
        explanation=row.explanation,
        reason_code=row.reason_code,
        superseded=row.superseded,
        created_at=row.created_at,
        links=[
            ClaimEvidenceIn(
                evidence_id=link.evidence_id,
                relation=EvidenceRelation(link.relation),
                quote=link.quote,
                condition=link.condition,
            )
            for link in links
        ],
    )


def report_record(row: Report) -> ReportRecord:
    return ReportRecord(
        id=row.id,
        run_id=row.run_id,
        version=row.version,
        markdown=row.markdown,
        doc=ReportDoc.model_validate(row.doc_json),
        created_at=row.created_at,
    )


async def _supersede(s: AsyncSession, run_id: UUID, task_keys: list[str], before_round: int) -> int:
    if not task_keys:
        return 0
    ids = (
        await s.execute(
            update(Claim)
            .where(
                Claim.run_id == run_id,
                Claim.task_key.in_(task_keys),
                Claim.round < before_round,
                Claim.superseded.is_(False),
            )
            .values(superseded=True)
            .returning(Claim.id)
        )
    ).all()
    return len(ids)


class PgClaimStore:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], worker_id: str) -> None:
        self._sm = sessionmaker
        self._worker_id = worker_id

    async def _fence(self, s: AsyncSession, run_id: UUID) -> None:
        if not await repo.hold_lease(s, run_id, self._worker_id):
            raise LeaseLost(str(run_id))

    # ------------------------------------------------------------------ claims

    async def add_claims(
        self, run_id: UUID, claims: list[ClaimIn], *, supersede_before_round: int | None = None
    ) -> list[ClaimRecord]:
        now = datetime.now(UTC)
        async with self._sm.begin() as s:
            await self._fence(s, run_id)
            linked = {link.evidence_id for c in claims for link in c.links}
            if linked:
                found = set(
                    (
                        await s.execute(
                            select(Evidence.id).where(
                                Evidence.run_id == run_id, Evidence.id.in_(list(linked))
                            )
                        )
                    ).scalars()
                )
                if found != linked:
                    # Defence in depth: a citation must never point into another run (EV-04).
                    raise ValueError("claim links evidence outside this run")
            if supersede_before_round is not None:
                await _supersede(
                    s, run_id, sorted({c.task_key for c in claims}), supersede_before_round
                )
            records: list[ClaimRecord] = []
            rows: list[Claim] = []
            for c in claims:
                rec = ClaimRecord(**c.model_dump(), id=uuid.uuid4(), run_id=run_id, created_at=now)
                records.append(rec)
                rows.append(
                    Claim(
                        id=rec.id,
                        run_id=run_id,
                        task_key=c.task_key,
                        round=c.round,
                        text=c.text,
                        conditions=c.conditions,
                        verdict=c.verdict.value,
                        explanation=c.explanation,
                        reason_code=c.reason_code,
                        superseded=False,
                        created_at=now,
                    )
                )
            # Claims first (one INSERT, identity `ordinal` allocated in input order), then links.
            s.add_all(rows)
            await s.flush()
            s.add_all(
                ClaimEvidence(
                    claim_id=rec.id,
                    position=i,
                    evidence_id=link.evidence_id,
                    relation=link.relation.value,
                    quote=link.quote,
                    condition=link.condition,
                )
                for rec in records
                for i, link in enumerate(rec.links)
            )
            await s.flush()
        return records

    async def supersede_claims(self, run_id: UUID, task_keys: list[str], before_round: int) -> int:
        async with self._sm.begin() as s:
            await self._fence(s, run_id)
            return await _supersede(s, run_id, task_keys, before_round)

    async def list_claims(
        self, run_id: UUID, *, include_superseded: bool = False
    ) -> list[ClaimRecord]:
        async with self._sm() as s:
            claims, links = await repo.list_claims(s, run_id, include_superseded)
        return [claim_record(c, [link for link, _ in links[c.id]]) for c in claims]

    # ----------------------------------------------------------------- reports

    async def save_report(self, run_id: UUID, markdown: str, doc: ReportDoc) -> ReportRecord:
        async with self._sm.begin() as s:
            await self._fence(s, run_id)
            await repo.lock_run_reports(s, run_id)
            current = (
                await s.execute(
                    select(func.coalesce(func.max(Report.version), 0)).where(
                        Report.run_id == run_id
                    )
                )
            ).scalar_one()
            row = Report(
                id=uuid.uuid4(),
                run_id=run_id,
                version=current + 1,
                markdown=markdown,
                doc_json=doc.model_dump(mode="json"),
                created_at=datetime.now(UTC),
            )
            s.add(row)
            await s.flush()
            return ReportRecord(
                id=row.id,
                run_id=run_id,
                version=row.version,
                markdown=markdown,
                doc=doc,
                created_at=row.created_at,
            )

    async def latest_report(self, run_id: UUID) -> ReportRecord | None:
        async with self._sm() as s:
            row = await repo.latest_report(s, run_id)
        return None if row is None else report_record(row)
