"""PgClaimStore against the shared ClaimStorePort/ReportStorePort contract (EV-04, EV-05, FR-04)
plus the Postgres-specific guarantees: lease fencing, cross-run citation rejection, concurrent
report versions, cascade delete."""

import asyncio
import uuid

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Claim, ClaimEvidence, Report, Run
from app.graph.store import LeaseLost
from app.schemas.claims import ClaimEvidenceIn, ClaimIn, EvidenceRelation, Verdict
from app.schemas.runs import RunCreate
from app.services.claim_store import PgClaimStore
from app.services.evidence_store import PgEvidenceStore
from app.services.run_service import RunService
from tests.unit.test_claim_store_contract import CHECKS, Check, make_claim, make_doc, seed_evidence

pytestmark = pytest.mark.db

WORKER = "w-claims"


async def _leased_run(sm: async_sessionmaker[AsyncSession], worker_id: str = WORKER) -> uuid.UUID:
    run_id = (await RunService(sm).create("alice", RunCreate(topic="Edge AI boards"), None)).run_id
    async with sm.begin() as s:
        await s.execute(update(Run).where(Run.id == run_id).values(lease_owner=worker_id))
    return run_id


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
async def test_t06_ev04_pg_claim_store_contract(
    sessionmaker: async_sessionmaker[AsyncSession], check: Check
) -> None:
    run_id = await _leased_run(sessionmaker)
    await check(PgClaimStore(sessionmaker, WORKER), PgEvidenceStore(sessionmaker, WORKER), run_id)


async def test_t06_ev04_link_to_evidence_of_other_run_rejected(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    evidence = PgEvidenceStore(sessionmaker, WORKER)
    store = PgClaimStore(sessionmaker, WORKER)
    mine, other = await _leased_run(sessionmaker), await _leased_run(sessionmaker)
    (own,) = await seed_evidence(evidence, mine, 1)
    (foreign,) = await seed_evidence(evidence, other, 1)
    with pytest.raises(ValueError):
        await store.add_claims(mine, [make_claim(own), make_claim(foreign)])
    async with sessionmaker() as s:
        assert await s.scalar(select(func.count()).select_from(Claim)) == 0
        assert await s.scalar(select(func.count()).select_from(ClaimEvidence)) == 0


async def test_ev05_links_keep_order_relation_and_conditions(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    evidence = PgEvidenceStore(sessionmaker, WORKER)
    store = PgClaimStore(sessionmaker, WORKER)
    e1, e2, e3 = await seed_evidence(evidence, run_id, 3)
    claim = ClaimIn(
        task_key="t2",
        round=1,
        text="Board X draws 1 W",
        conditions="at 240 MHz",
        verdict=Verdict.CONTRADICTED,
        explanation="sources disagree",
        reason_code="conflict",
        links=[
            ClaimEvidenceIn(evidence_id=e3, relation=EvidenceRelation.CONTRADICTS, quote="2 W"),
            ClaimEvidenceIn(
                evidence_id=e1,
                relation=EvidenceRelation.SUPPORTS,
                quote="1 W",
                condition="idle, 2025 firmware",
            ),
            ClaimEvidenceIn(evidence_id=e2, relation=EvidenceRelation.CONTEXT, quote="board"),
        ],
    )
    (rec,) = await store.add_claims(run_id, [claim])
    (listed,) = await store.list_claims(run_id)
    assert listed.id == rec.id
    assert listed.model_dump(exclude={"created_at"}) == rec.model_dump(exclude={"created_at"})
    assert [link.evidence_id for link in listed.links] == [e3, e1, e2]
    assert listed.links[1].condition == "idle, 2025 firmware"
    assert listed.verdict == Verdict.CONTRADICTED and listed.reason_code == "conflict"
    assert await store.add_claims(run_id, []) == []


async def test_t10_ev04_claim_and_report_writes_fenced_by_lease(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker, worker_id="w-owner")
    (ev,) = await seed_evidence(PgEvidenceStore(sessionmaker, "w-owner"), run_id, 1)
    intruder = PgClaimStore(sessionmaker, WORKER)
    with pytest.raises(LeaseLost):
        await intruder.add_claims(run_id, [make_claim(ev)])
    with pytest.raises(LeaseLost):
        await intruder.supersede_claims(run_id, ["t1"], before_round=1)
    with pytest.raises(LeaseLost):
        await intruder.save_report(run_id, "#", make_doc(run_id))
    async with sessionmaker() as s:
        assert await s.scalar(select(func.count()).select_from(Claim)) == 0
        assert await s.scalar(select(func.count()).select_from(Report)) == 0
    # Reads are not fenced (the API reads while the worker writes).
    assert await intruder.list_claims(run_id) == []
    assert await intruder.latest_report(run_id) is None


async def test_fr04_concurrent_save_report_gets_consecutive_versions(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    store = PgClaimStore(sessionmaker, WORKER)
    recs = await asyncio.gather(
        *(store.save_report(run_id, f"# v{i}", make_doc(run_id, str(i))) for i in range(8))
    )
    assert sorted(r.version for r in recs) == list(range(1, 9))
    latest = await store.latest_report(run_id)
    assert latest is not None and latest.version == 8
    by_version = {r.version: r for r in recs}
    assert latest.id == by_version[8].id and latest.markdown == by_version[8].markdown
    assert latest.doc == by_version[8].doc  # JSONB round-trip keeps Decimal/datetime values


async def test_fr04_report_versions_are_per_run(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    a, b = await _leased_run(sessionmaker), await _leased_run(sessionmaker)
    store = PgClaimStore(sessionmaker, WORKER)
    await store.save_report(a, "# a1", make_doc(a))
    await store.save_report(a, "# a2", make_doc(a))
    rb = await store.save_report(b, "# b1", make_doc(b))
    assert rb.version == 1
    assert await store.latest_report(uuid.uuid4()) is None


async def test_claims_and_reports_removed_with_run(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    run_id = await _leased_run(sessionmaker)
    store = PgClaimStore(sessionmaker, WORKER)
    (ev,) = await seed_evidence(PgEvidenceStore(sessionmaker, WORKER), run_id, 1)
    await store.add_claims(run_id, [make_claim(ev)])
    await store.save_report(run_id, "#", make_doc(run_id))
    async with sessionmaker.begin() as s:
        await s.delete(await s.get(Run, run_id))
    async with sessionmaker() as s:
        for model in (Claim, ClaimEvidence, Report):
            assert await s.scalar(select(func.count()).select_from(model)) == 0
