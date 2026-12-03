"""Contract for ClaimStorePort + ReportStorePort (EV-04, FR-04). Every implementation must pass.

A check receives (store, evidence_store, run_id): `store` implements both claim and report
ports, `evidence_store` is the evidence store of the same backend, and `run_id` is a run the
stores may write to. The Postgres implementation reuses CHECKS in tests/integration/.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest

from app.graph.claim_store import InMemoryClaimStore
from app.graph.evidence_store import EvidenceStorePort, InMemoryEvidenceStore
from app.graph.store import LeaseLost
from app.schemas.claims import ClaimEvidenceIn, ClaimIn, EvidenceRelation, Verdict
from app.schemas.common import Usage
from app.schemas.report import ReportDoc, ReportStats
from tests.unit.test_evidence_store_contract import make_passage, make_source

Check = Callable[[Any, EvidenceStorePort, UUID], Awaitable[None]]


async def seed_evidence(evidence: EvidenceStorePort, run_id: UUID, n: int = 2) -> list[UUID]:
    src, _ = await evidence.add_source(run_id, make_source(f"https://seed.test/{uuid.uuid4()}"))
    return await evidence.add_passages(
        run_id, src.id, "t1", [make_passage(f"passage {i} {uuid.uuid4()}") for i in range(n)]
    )


def make_claim(
    evidence_id: UUID, *, task: str = "t1", rnd: int = 0, text: str = "A is 42"
) -> ClaimIn:
    return ClaimIn(
        task_key=task,
        round=rnd,
        text=text,
        verdict=Verdict.SUPPORTED,
        links=[
            ClaimEvidenceIn(
                evidence_id=evidence_id, relation=EvidenceRelation.SUPPORTS, quote="A is 42"
            )
        ],
    )


def make_doc(run_id: UUID, summary: str = "summary") -> ReportDoc:
    return ReportDoc(
        run_id=run_id,
        language="en",
        topic="topic",
        scope=None,
        mode="deterministic",
        complete=False,
        partial_reason="test",
        executive_summary=summary,
        question_and_scope=[],
        method=[],
        findings=[],
        conflicts=[],
        unresolved=[],
        open_questions=[],
        limitations=[],
        bibliography=[],
        stats=ReportStats(
            usage=Usage(),
            cost_usd=Usage().cost_usd,
            duration_seconds=None,
            research_rounds=0,
            tasks=0,
            sources=0,
            evidence=0,
            claims_by_verdict={},
            model=None,
            provider=None,
        ),
        generated_at=datetime.now(UTC),
    )


async def check_ev04_claims_roundtrip_in_order(
    store: Any, evidence: EvidenceStorePort, run_id: UUID
) -> None:
    e1, e2 = await seed_evidence(evidence, run_id)
    recs = await store.add_claims(
        run_id, [make_claim(e1, text="first"), make_claim(e2, text="second")]
    )
    assert [r.text for r in recs] == ["first", "second"]
    listed = await store.list_claims(run_id)
    assert [c.id for c in listed] == [r.id for r in recs]
    assert listed[0].links[0].evidence_id == e1
    assert listed[0].links[0].relation == EvidenceRelation.SUPPORTS
    assert listed[0].verdict == Verdict.SUPPORTED


async def check_ev04_link_to_foreign_evidence_rejected(
    store: Any, evidence: EvidenceStorePort, run_id: UUID
) -> None:
    (mine,) = await seed_evidence(evidence, run_id, 1)
    with pytest.raises(ValueError):
        await store.add_claims(run_id, [make_claim(mine), make_claim(uuid.uuid4())])
    assert await store.list_claims(run_id) == []  # all-or-nothing


async def check_supersede_older_rounds(
    store: Any, evidence: EvidenceStorePort, run_id: UUID
) -> None:
    (e,) = await seed_evidence(evidence, run_id, 1)
    await store.add_claims(
        run_id,
        [
            make_claim(e, task="t1", rnd=0),
            make_claim(e, task="t2", rnd=0),
            make_claim(e, task="t1", rnd=1),
        ],
    )
    assert await store.supersede_claims(run_id, ["t1"], before_round=1) == 1
    visible = await store.list_claims(run_id)
    assert sorted((c.task_key, c.round) for c in visible) == [("t1", 1), ("t2", 0)]
    every = await store.list_claims(run_id, include_superseded=True)
    assert len(every) == 3 and sum(c.superseded for c in every) == 1


async def check_l1_add_claims_supersedes_in_same_transaction(
    store: Any, evidence: EvidenceStorePort, run_id: UUID
) -> None:
    (e,) = await seed_evidence(evidence, run_id, 1)
    await store.add_claims(
        run_id,
        [
            make_claim(e, task="t1", rnd=0),
            make_claim(e, task="t2", rnd=0),
            make_claim(e, task="t3", rnd=0),
        ],
    )
    await store.add_claims(run_id, [make_claim(e, task="t1", rnd=1)], supersede_before_round=1)
    visible = await store.list_claims(run_id)
    assert sorted((c.task_key, c.round) for c in visible) == [("t1", 1), ("t2", 0), ("t3", 0)]
    # A rejected batch supersedes nothing (all-or-nothing, Sprint 3 security review L1).
    with pytest.raises(ValueError):
        await store.add_claims(
            run_id, [make_claim(uuid.uuid4(), task="t3", rnd=1)], supersede_before_round=1
        )
    assert ("t3", 0) in {(c.task_key, c.round) for c in await store.list_claims(run_id)}


async def check_fr04_report_versions(store: Any, evidence: EvidenceStorePort, run_id: UUID) -> None:
    assert await store.latest_report(run_id) is None
    r1 = await store.save_report(run_id, "# v1", make_doc(run_id, "one"))
    r2 = await store.save_report(run_id, "# v2", make_doc(run_id, "two"))
    assert (r1.version, r2.version) == (1, 2)
    latest = await store.latest_report(run_id)
    assert latest is not None and latest.id == r2.id
    assert latest.markdown == "# v2" and latest.doc.executive_summary == "two"


CHECKS: list[Check] = [
    check_ev04_claims_roundtrip_in_order,
    check_ev04_link_to_foreign_evidence_rejected,
    check_supersede_older_rounds,
    check_l1_add_claims_supersedes_in_same_transaction,
    check_fr04_report_versions,
]


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
async def test_in_memory_claim_store_contract(check: Check) -> None:
    evidence = InMemoryEvidenceStore()
    await check(InMemoryClaimStore(evidence=evidence), evidence, uuid.uuid4())


async def test_claim_writes_fenced_by_lease() -> None:
    store = InMemoryClaimStore()
    run_id = uuid.uuid4()
    store.lost.add(run_id)
    with pytest.raises(LeaseLost):
        await store.save_report(run_id, "#", make_doc(run_id))
