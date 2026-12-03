"""Low-level data access. Functions take an open session; callers own the transaction."""

import uuid
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from sqlalchemy import func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Checkpoint,
    Claim,
    ClaimEvidence,
    Event,
    Evidence,
    Idempotency,
    Report,
    Run,
    Source,
    Task,
)
from app.schemas.common import ACTIVE_STATUSES, RunStatus

ACTIVE = [s.value for s in ACTIVE_STATUSES]

# Namespaces for per-run advisory locks (two-int form:
# pg_advisory_xact_lock(namespace, hashtext(run_id))).
EVIDENCE_LOCK_NAMESPACE = 4501
REPORT_LOCK_NAMESPACE = 4502


async def append_event(
    session: AsyncSession, run_id: uuid.UUID, event_type: str, payload: dict[str, Any]
) -> int:
    """Append an event with a per-run gap-free sequence number.

    Bumping `runs.event_seq` takes the run's row lock, so concurrent writers for the same run
    serialize and commit in sequence order — which is what Last-Event-ID resumption relies on.
    """
    seq = (
        await session.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(event_seq=Run.event_seq + 1)
            .returning(Run.event_seq)
        )
    ).scalar_one()
    session.add(Event(run_id=run_id, seq=seq, event_type=event_type, payload=payload))
    return seq


async def get_owned_run(session: AsyncSession, owner_id: str, run_id: uuid.UUID) -> Run | None:
    return (
        await session.execute(select(Run).where(Run.id == run_id, Run.owner_id == owner_id))
    ).scalar_one_or_none()


async def get_idempotency(session: AsyncSession, owner_id: str, key: str) -> Idempotency | None:
    return await session.get(Idempotency, (owner_id, key))


async def list_tasks(session: AsyncSession, run_id: uuid.UUID) -> Sequence[Task]:
    return (
        (await session.execute(select(Task).where(Task.run_id == run_id).order_by(Task.task_key)))
        .scalars()
        .all()
    )


async def list_events(
    session: AsyncSession, run_id: uuid.UUID, after_seq: int, limit: int
) -> Sequence[Event]:
    return (
        (
            await session.execute(
                select(Event)
                .where(Event.run_id == run_id, Event.seq > after_seq)
                .order_by(Event.seq)
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )


async def fail_exhausted_runs(session: AsyncSession, max_claims: int) -> Sequence[uuid.UUID]:
    """Runs whose lease expired after `max_claims` attempts are marked FAILED instead of being
    retried forever (crash loops)."""
    ids = (
        (
            await session.execute(
                update(Run)
                .where(
                    Run.status.in_(ACTIVE),
                    Run.status != RunStatus.QUEUED.value,
                    Run.lease_until < func.now(),
                    Run.claim_count >= max_claims,
                )
                .values(
                    status=RunStatus.FAILED.value,
                    lease_owner=None,
                    lease_until=None,
                    partial_reason="worker crashed repeatedly",
                    state_version=Run.state_version + 1,
                )
                .returning(Run.id)
            )
        )
        .scalars()
        .all()
    )
    for run_id in ids:
        await append_event(session, run_id, "run_failed", {"reason": "max_claims_exceeded"})
    return ids


async def claim_next_run(
    session: AsyncSession, worker_id: str, lease_seconds: int, max_claims: int
) -> Run | None:
    """Claim one runnable job: a QUEUED run, or an active run whose lease has expired (NFR-02).

    `FOR UPDATE SKIP LOCKED` lets many workers poll concurrently without double-claiming.
    """
    candidate = (
        select(Run.id)
        .where(
            Run.status.in_(ACTIVE),
            or_(Run.lease_until.is_(None), Run.lease_until < func.now()),
            Run.claim_count < max_claims,
        )
        .order_by(Run.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    run = (
        await session.execute(
            update(Run)
            .where(Run.id == candidate)
            .values(
                lease_owner=worker_id,
                lease_until=func.now() + timedelta(seconds=lease_seconds),
                claim_count=Run.claim_count + 1,
            )
            .returning(Run)
        )
    ).scalar_one_or_none()
    return run


async def renew_lease(
    session: AsyncSession, run_id: uuid.UUID, worker_id: str, lease_seconds: int
) -> bool:
    result = await session.execute(
        update(Run)
        .where(Run.id == run_id, Run.lease_owner == worker_id)
        .values(lease_until=func.now() + timedelta(seconds=lease_seconds))
        .returning(Run.id)
    )
    return result.scalar_one_or_none() is not None


async def release_lease(session: AsyncSession, run_id: uuid.UUID, worker_id: str) -> None:
    await session.execute(
        update(Run)
        .where(Run.id == run_id, Run.lease_owner == worker_id)
        .values(lease_owner=None, lease_until=None)
    )


async def latest_checkpoint(session: AsyncSession, run_id: uuid.UUID) -> Checkpoint | None:
    return (
        await session.execute(
            select(Checkpoint)
            .where(Checkpoint.run_id == run_id)
            .order_by(Checkpoint.version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


# ------------------------------------------------------------------ evidence (EV-01, EV-02)


async def hold_lease(session: AsyncSession, run_id: uuid.UUID, worker_id: str) -> bool:
    """Lease fence for writes: True if `worker_id` owns the run. The row is locked FOR SHARE
    until the transaction ends, so the lease cannot change hands before our writes commit
    (claim/renew/commit updates of the run row wait for us)."""
    row = (
        await session.execute(
            select(Run.id)
            .where(Run.id == run_id, Run.lease_owner == worker_id)
            .with_for_update(read=True)
        )
    ).scalar_one_or_none()
    return row is not None


async def lock_run_evidence(session: AsyncSession, run_id: uuid.UUID) -> None:
    """Serialize evidence-store writes of one run until the transaction ends. Makes
    find-then-insert source dedup race-free and keeps `evidence.ordinal` commit order equal to
    allocation order within a run (no gaps for keyset pagination readers)."""
    await _advisory_xact_lock(session, EVIDENCE_LOCK_NAMESPACE, run_id)


async def lock_run_reports(session: AsyncSession, run_id: uuid.UUID) -> None:
    """Serialize report writes of one run until the transaction ends, so concurrent
    `save_report` calls get consecutive versions instead of a unique violation. (The lease fence
    holds the run row only FOR SHARE, which concurrent writers can share.)"""
    await _advisory_xact_lock(session, REPORT_LOCK_NAMESPACE, run_id)


async def _advisory_xact_lock(session: AsyncSession, namespace: int, run_id: uuid.UUID) -> None:
    await session.execute(
        text("SELECT pg_advisory_xact_lock(:ns, hashtext(:rid))"),
        {"ns": namespace, "rid": str(run_id)},
    )


async def find_duplicate_source(
    session: AsyncSession, run_id: uuid.UUID, url_keys: list[str], content_hash: str | None
) -> Source | None:
    """Oldest source of the run sharing any normalized URL key or the content hash."""
    match = Source.url_keys.overlap(url_keys)
    if content_hash is not None:
        match = or_(match, Source.content_hash == content_hash)
    return (
        await session.execute(
            select(Source)
            .where(Source.run_id == run_id, match)
            .order_by(Source.created_at, Source.id)
            .limit(1)
        )
    ).scalar_one_or_none()


async def list_evidence_page(
    session: AsyncSession,
    run_id: uuid.UUID,
    after_ordinal: int,
    limit: int,
    task_key: str | None = None,
) -> Sequence[tuple[Evidence, Source]]:
    """Keyset page of a run's evidence with its source, ordered by `ordinal`."""
    stmt = (
        select(Evidence, Source)
        .join(Source, Source.id == Evidence.source_id)
        .where(Evidence.run_id == run_id, Evidence.ordinal > after_ordinal)
        .order_by(Evidence.ordinal)
        .limit(limit)
    )
    if task_key is not None:
        stmt = stmt.where(Evidence.task_key == task_key)
    return [(e, src) for e, src in await session.execute(stmt)]


async def get_evidence_with_source(
    session: AsyncSession, run_id: uuid.UUID, evidence_id: uuid.UUID
) -> tuple[Evidence, Source] | None:
    row = (
        await session.execute(
            select(Evidence, Source)
            .join(Source, Source.id == Evidence.source_id)
            .where(Evidence.run_id == run_id, Evidence.id == evidence_id)
        )
    ).one_or_none()
    return None if row is None else (row[0], row[1])


# ------------------------------------------------------------------ claims, reports (EV-04)


async def list_claims(
    session: AsyncSession, run_id: uuid.UUID, include_superseded: bool
) -> tuple[Sequence[Claim], dict[uuid.UUID, list[tuple[ClaimEvidence, uuid.UUID]]]]:
    """Claims of a run in insertion order, plus each claim's links in link order paired with
    the linked evidence's source id."""
    stmt = select(Claim).where(Claim.run_id == run_id).order_by(Claim.ordinal)
    if not include_superseded:
        stmt = stmt.where(Claim.superseded.is_(False))
    claims = (await session.execute(stmt)).scalars().all()
    links: dict[uuid.UUID, list[tuple[ClaimEvidence, uuid.UUID]]] = {c.id: [] for c in claims}
    if claims:
        rows = await session.execute(
            select(ClaimEvidence, Evidence.source_id)
            .join(Evidence, Evidence.id == ClaimEvidence.evidence_id)
            .where(ClaimEvidence.claim_id.in_(list(links)))
            .order_by(ClaimEvidence.claim_id, ClaimEvidence.position)
        )
        for link, source_id in rows:
            links[link.claim_id].append((link, source_id))
    return claims, links


async def latest_report(session: AsyncSession, run_id: uuid.UUID) -> Report | None:
    return (
        await session.execute(
            select(Report).where(Report.run_id == run_id).order_by(Report.version.desc()).limit(1)
        )
    ).scalar_one_or_none()
