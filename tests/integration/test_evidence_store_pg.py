"""PgEvidenceStore against the shared EvidenceStorePort contract (EV-01, EV-02) plus the
Postgres-specific guarantees: per-run scoping, lease fencing, concurrent dedup, task results."""

import asyncio
import uuid

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Evidence, Run, Source, Task, TaskResult
from app.graph.store import LeaseLost
from app.schemas.common import TaskStatus
from app.schemas.evidence import SourceStatus, TaskResearchResult
from app.schemas.runs import RunCreate
from app.services.evidence_store import PgEvidenceStore
from app.services.run_service import RunService
from tests.unit.test_evidence_store_contract import CHECKS, Check, make_passage, make_source

pytestmark = pytest.mark.db

WORKER = "w-evidence"


async def _leased_run(
    sm: async_sessionmaker[AsyncSession], worker_id: str = WORKER, owner: str = "alice"
) -> uuid.UUID:
    run_id = (await RunService(sm).create(owner, RunCreate(topic="Edge AI boards"), None)).run_id
    async with sm.begin() as s:
        await s.execute(update(Run).where(Run.id == run_id).values(lease_owner=worker_id))
    return run_id


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
async def test_t02_ev01_pg_store_contract(
    sessionmaker: async_sessionmaker[AsyncSession], check: Check
) -> None:
    run_id = await _leased_run(sessionmaker)
    await check(PgEvidenceStore(sessionmaker, WORKER), run_id)


async def test_ev01_sources_are_scoped_per_run(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    store = PgEvidenceStore(sessionmaker, WORKER)
    r1, r2 = await _leased_run(sessionmaker), await _leased_run(sessionmaker)
    a, _ = await store.add_source(r1, make_source("https://a.test/x"))
    b, created = await store.add_source(r2, make_source("https://a.test/x"))
    assert created and a.id != b.id
    assert b.run_id == r2

    ids = await store.add_passages(r1, a.id, "t1", [make_passage("alpha")])
    assert await store.get_evidence(r2, ids) == []
    with pytest.raises(KeyError):
        await store.add_passages(r2, a.id, "t1", [make_passage("beta")])


async def test_t10_ev01_writes_fenced_by_lease(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker, worker_id="w-other")
    store = PgEvidenceStore(sessionmaker, WORKER)
    with pytest.raises(LeaseLost):
        await store.add_source(run_id, make_source("https://a.test/x"))
    with pytest.raises(LeaseLost):
        await store.save_task_result(run_id, TaskResearchResult(task_key="t1", status="DONE"))

    owner_store = PgEvidenceStore(sessionmaker, "w-other")
    src, _ = await owner_store.add_source(run_id, make_source("https://a.test/x"))
    with pytest.raises(LeaseLost):
        await store.add_passages(run_id, src.id, "t1", [make_passage("alpha")])

    async with sessionmaker() as s:
        assert (await s.execute(select(func.count()).select_from(Evidence))).scalar_one() == 0
        assert (await s.execute(select(func.count()).select_from(TaskResult))).scalar_one() == 0


async def test_t02_or01_concurrent_add_source_same_url_yields_one_row(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    store = PgEvidenceStore(sessionmaker, WORKER)
    results = await asyncio.gather(
        *(
            store.add_source(run_id, make_source(f"https://Example.com/doc?utm_source={i}"))
            for i in range(10)
        )
    )
    assert len({rec.id for rec, _ in results}) == 1
    assert sum(created for _, created in results) == 1
    async with sessionmaker() as s:
        count = (
            await s.execute(select(func.count()).select_from(Source).where(Source.run_id == run_id))
        ).scalar_one()
    assert count == 1


async def test_ev02_concurrent_add_passages_dedup(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    store = PgEvidenceStore(sessionmaker, WORKER)
    src, _ = await store.add_source(run_id, make_source("https://a.test/p"))
    batch = [make_passage("alpha", "c0"), make_passage("beta", "c1")]
    results = await asyncio.gather(
        *(store.add_passages(run_id, src.id, f"t{i}", batch) for i in range(5))
    )
    assert all(r == results[0] for r in results)
    assert len(set(results[0])) == 2


async def test_ev02_duplicate_passage_within_batch_and_empty_batch(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    store = PgEvidenceStore(sessionmaker, WORKER)
    src, _ = await store.add_source(run_id, make_source("https://a.test/p"))
    ids = await store.add_passages(
        run_id, src.id, "t1", [make_passage("alpha", "c0"), make_passage("alpha", "c9")]
    )
    assert ids[0] == ids[1]
    rows = await store.get_evidence(run_id, ids[:1])
    assert rows[0].locator == "c0"
    assert await store.add_passages(run_id, src.id, "t1", []) == []
    assert await store.get_evidence(run_id, []) == []


async def test_ev01_upgrade_keeps_old_url_keys(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    """A snippet upgraded by a fetch found under another URL (same content) must stay findable
    under its original URL; otherwise a re-add would hit the (run_id, normalized_url) unique."""
    run_id = await _leased_run(sessionmaker)
    store = PgEvidenceStore(sessionmaker, WORKER)
    snip, _ = await store.add_source(
        run_id,
        make_source("https://a.test/old", status=SourceStatus.SNIPPET_ONLY, content_hash="b" * 64),
    )
    full, created = await store.add_source(
        run_id, make_source("https://mirror.test/new", content_hash="b" * 64)
    )
    assert not created and full.id == snip.id and full.status == SourceStatus.FETCHED
    assert full.normalized_url == snip.normalized_url
    again, created = await store.add_source(
        run_id, make_source("https://a.test/old", content_hash="c" * 64)
    )
    assert not created and again.id == snip.id
    assert again.url == "https://mirror.test/new"

    # A FETCHED source is not overwritten by a later snippet.
    worse, _ = await store.add_source(
        run_id, make_source("https://a.test/old", status=SourceStatus.SNIPPET_ONLY)
    )
    assert worse.status == SourceStatus.FETCHED


async def test_or02_task_results_per_round_leave_task_rows_alone(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    """Results live in task_results keyed by (run, task, round); the planner-owned tasks rows
    (question, status) are not touched and need not exist."""
    run_id = await _leased_run(sessionmaker)
    store = PgEvidenceStore(sessionmaker, WORKER)
    async with sessionmaker.begin() as s:
        s.add(Task(run_id=run_id, task_key="t1", question="Q1?", status=TaskStatus.RUNNING.value))
        s.add(Task(run_id=run_id, task_key="t3", question="Q3?", status=TaskStatus.PENDING.value))

    ev_id = uuid.uuid4()
    await store.save_task_result(
        run_id, TaskResearchResult(task_key="t1", status="DONE", evidence_ids=[ev_id])
    )
    await store.save_task_result(
        run_id, TaskResearchResult(task_key="t2", status="FAILED", note="tool budget exhausted")
    )
    await store.save_task_result(
        run_id, TaskResearchResult(task_key="t1", round=2, status="DONE", note="round 2")
    )
    loaded = await store.load_task_results(run_id)
    assert set(loaded) == {"t1", "t2"}  # t3 has no result yet
    assert loaded["t1"].evidence_ids == [ev_id]
    assert loaded["t2"].note == "tool budget exhausted"
    assert await store.load_task_results(run_id, round=1) == {}
    latest = await store.load_task_results(run_id, round=None)
    assert latest["t1"].note == "round 2" and latest["t2"].round == 0

    async with sessionmaker() as s:
        rows = {
            t.task_key: t
            for t in (await s.execute(select(Task).where(Task.run_id == run_id))).scalars()
        }
        n_results = await s.scalar(
            select(func.count()).select_from(TaskResult).where(TaskResult.run_id == run_id)
        )
    assert set(rows) == {"t1", "t3"}
    assert rows["t1"].question == "Q1?" and rows["t1"].status == TaskStatus.RUNNING.value
    assert rows["t1"].result_json is None
    assert n_results == 3
    other = PgEvidenceStore(sessionmaker, WORKER)
    assert await other.load_task_results(uuid.uuid4()) == {}
    assert await other.task_results_all_rounds(uuid.uuid4()) == {}


async def test_evidence_rows_removed_with_run(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    store = PgEvidenceStore(sessionmaker, WORKER)
    src, _ = await store.add_source(run_id, make_source("https://a.test/p"))
    await store.add_passages(run_id, src.id, "t1", [make_passage("alpha")])
    async with sessionmaker.begin() as s:
        await s.delete(await s.get(Run, run_id))
    async with sessionmaker() as s:
        assert (await s.execute(select(func.count()).select_from(Source))).scalar_one() == 0
        assert (await s.execute(select(func.count()).select_from(Evidence))).scalar_one() == 0
        assert (await s.execute(select(func.count()).select_from(TaskResult))).scalar_one() == 0
