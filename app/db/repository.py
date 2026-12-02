"""Low-level data access. Functions take an open session; callers own the transaction."""

import uuid
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Checkpoint, Event, Idempotency, Run, Task
from app.schemas.common import ACTIVE_STATUSES, RunStatus

ACTIVE = [s.value for s in ACTIVE_STATUSES]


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
