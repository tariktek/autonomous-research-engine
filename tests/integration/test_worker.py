import uuid
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import repository as repo
from app.db.models import Checkpoint, Event, Run, Task
from app.graph.store import EventSpec, LeaseLost
from app.llm.fake import FakeProvider
from app.schemas.common import RunStatus
from app.schemas.runs import RunCreate
from app.schemas.state import RunState
from app.services.run_service import RunService
from app.services.run_store import PgRunStore
from worker.main import Worker

pytestmark = pytest.mark.db


class WorkerKilled(BaseException):
    """Simulates the process dying: not an Exception, so nothing in the worker catches it."""


class DyingStore(PgRunStore):
    def __init__(self, sm: async_sessionmaker[AsyncSession], worker_id: str, die_at: str) -> None:
        super().__init__(sm, worker_id)
        self._die_at = die_at

    async def commit_node(
        self, run_id: uuid.UUID, node: str, state: RunState, events: list[EventSpec]
    ) -> int:
        if node == self._die_at:
            raise WorkerKilled(node)
        return await super().commit_node(run_id, node, state, events)


def _worker(
    sm: async_sessionmaker[AsyncSession], settings: Settings, wid: str, **kw: Any
) -> Worker:
    return Worker(
        sessionmaker=sm, llm=kw.pop("llm", FakeProvider()), settings=settings, worker_id=wid, **kw
    )


async def _create(sm: async_sessionmaker[AsyncSession], topic: str = "Edge AI boards") -> uuid.UUID:
    return (await RunService(sm).create("alice", RunCreate(topic=topic), None)).run_id


async def _run(sm: async_sessionmaker[AsyncSession], run_id: uuid.UUID) -> Run:
    async with sm() as s:
        run = await s.get(Run, run_id)
        assert run is not None
        return run


async def _event_types(sm: async_sessionmaker[AsyncSession], run_id: uuid.UUID) -> list[str]:
    async with sm() as s:
        rows = await s.execute(
            select(Event.event_type).where(Event.run_id == run_id).order_by(Event.seq)
        )
        return list(rows.scalars())


async def _expire_lease(sm: async_sessionmaker[AsyncSession], run_id: uuid.UUID) -> None:
    async with sm.begin() as s:
        await s.execute(update(Run).where(Run.id == run_id).values(lease_until=Run.created_at))


async def test_fr03_run_executes_and_persists_progress(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _create(sessionmaker)
    assert await _worker(sessionmaker, test_settings, "w1").run_once()

    run = await _run(sessionmaker, run_id)
    assert run.status == RunStatus.PARTIAL  # research stage is a Sprint 1 stub
    assert run.lease_owner is None and run.lease_until is None
    assert run.usage_json["llm_calls"] == 1
    async with sessionmaker() as s:
        tasks = (await s.execute(select(Task).where(Task.run_id == run_id))).scalars().all()
        versions = (
            (await s.execute(select(Checkpoint.version).where(Checkpoint.run_id == run_id)))
            .scalars()
            .all()
        )
    assert len(tasks) == 3
    assert sorted(versions) == [1, 2, 3, 4, 5]  # start + 4 nodes
    types = await _event_types(sessionmaker, run_id)
    assert types[:3] == ["run_created", "run_started", "status_changed"]
    assert types[-1] == "run_finished"


async def test_nothing_to_claim_returns_false(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    assert not await _worker(sessionmaker, test_settings, "w1").run_once()


async def test_t03_or02_killed_worker_resumes_from_checkpoint(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _create(sessionmaker)

    llm_a = FakeProvider()
    worker_a = _worker(
        sessionmaker,
        test_settings,
        "worker-a",
        llm=llm_a,
        store_factory=lambda sm, wid: DyingStore(sm, wid, die_at="researcher"),
    )
    with pytest.raises(WorkerKilled):
        await worker_a.run_once()
    assert llm_a.calls_for("planner") == 1

    crashed = await _run(sessionmaker, run_id)
    assert crashed.status == RunStatus.RESEARCHING
    assert crashed.lease_owner == "worker-a"
    async with sessionmaker() as s:
        plan_before = sorted(
            (await s.execute(select(Task.question).where(Task.run_id == run_id))).scalars()
        )

    # While the lease is valid nobody else may take the run.
    llm_b = FakeProvider()
    worker_b = _worker(sessionmaker, test_settings, "worker-b", llm=llm_b)
    assert not await worker_b.run_once()

    await _expire_lease(sessionmaker, run_id)
    assert await worker_b.run_once()

    final = await _run(sessionmaker, run_id)
    assert final.status == RunStatus.PARTIAL
    assert final.claim_count == 2
    assert llm_b.calls_for("planner") == 0  # completed step was not re-run
    async with sessionmaker() as s:
        plan_after = sorted(
            (await s.execute(select(Task.question).where(Task.run_id == run_id))).scalars()
        )
    assert plan_after == plan_before
    assert "run_resumed" in await _event_types(sessionmaker, run_id)


async def test_or02_stale_worker_cannot_write_after_losing_lease(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _create(sessionmaker)
    async with sessionmaker.begin() as s:
        assert await repo.claim_next_run(s, "old", 30, 3) is not None
    await _expire_lease(sessionmaker, run_id)
    async with sessionmaker.begin() as s:
        assert await repo.claim_next_run(s, "new", 30, 3) is not None

    stale = PgRunStore(sessionmaker, "old")
    with pytest.raises(LeaseLost):
        await stale.check_control(run_id)
    state = RunState(
        run_id=run_id,
        owner_id="alice",
        topic="t",
        language="tr",
        limits=RunCreate(topic="xyz").limits,
        status=RunStatus.COMPLETED,
    )
    with pytest.raises(LeaseLost):
        await stale.commit_node(run_id, "writer", state, [])
    assert (await _run(sessionmaker, run_id)).status == RunStatus.QUEUED


async def test_nfr02_crash_looping_run_is_failed_after_max_claims(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _create(sessionmaker)
    async with sessionmaker.begin() as s:
        await s.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(status=RunStatus.PLANNING.value, claim_count=3, lease_owner="dead")
        )
    await _expire_lease(sessionmaker, run_id)
    assert not await _worker(sessionmaker, test_settings, "w1").run_once()
    run = await _run(sessionmaker, run_id)
    assert run.status == RunStatus.FAILED
    assert "run_failed" in await _event_types(sessionmaker, run_id)


async def test_t12_fr05_cancel_while_claimed_stops_before_next_node(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _create(sessionmaker)
    llm = FakeProvider()

    class CancelAfterPlanner(PgRunStore):
        async def commit_node(
            self, rid: uuid.UUID, node: str, state: RunState, events: list[EventSpec]
        ) -> int:
            version = await super().commit_node(rid, node, state, events)
            if node == "planner":
                await RunService(sessionmaker).cancel("alice", rid)
            return version

    worker = _worker(sessionmaker, test_settings, "w1", llm=llm, store_factory=CancelAfterPlanner)
    assert await worker.run_once()

    run = await _run(sessionmaker, run_id)
    assert run.status == RunStatus.CANCELLED
    assert llm.calls_for("planner") == 1
    async with sessionmaker() as s:
        tasks = (await s.execute(select(Task).where(Task.run_id == run_id))).scalars().all()
    assert len(tasks) == 3  # work done before the cancel is kept
    types = await _event_types(sessionmaker, run_id)
    assert "cancel_requested" in types and "run_cancelled" in types
    assert types.index("cancel_requested") < types.index("run_cancelled")
