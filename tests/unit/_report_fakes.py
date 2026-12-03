"""Seeded evidence + claims for writer / report tests. Claims are written straight into the claim
store (the verifier is built separately), so these tests do not depend on verifier behaviour."""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from app.graph.builder import GraphDeps
from app.graph.claim_store import InMemoryClaimStore
from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.store import InMemoryRunStore
from app.llm.fake import FakeProvider
from app.schemas.claims import ClaimEvidenceIn, ClaimIn, ClaimRecord, EvidenceRelation, Verdict
from app.schemas.common import RunStatus, TaskStatus
from app.schemas.evidence import (
    ExtractionMethod,
    PassageIn,
    SourceIn,
    SourceKind,
    SourceRecord,
    SourceStatus,
)
from app.schemas.state import RunState
from app.tools.urls import text_hash
from tests.unit._research_fakes import plan_of, subtask

NOW = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)

Link = tuple[UUID, EvidenceRelation, str]


def supports(eid: UUID, condition: str = "") -> Link:
    return (eid, EvidenceRelation.SUPPORTS, condition)


def contradicts(eid: UUID, condition: str = "") -> Link:
    return (eid, EvidenceRelation.CONTRADICTS, condition)


def context(eid: UUID, condition: str = "") -> Link:
    return (eid, EvidenceRelation.CONTEXT, condition)


def claim(
    text: str,
    verdict: Verdict,
    *links: Link,
    task: str = "t1",
    rnd: int = 0,
    conditions: str = "",
    reason_code: str | None = None,
) -> ClaimIn:
    return ClaimIn(
        task_key=task,
        round=rnd,
        text=text,
        conditions=conditions,
        verdict=verdict,
        reason_code=reason_code,
        links=[
            ClaimEvidenceIn(evidence_id=e, relation=r, quote="quote", condition=c)
            for e, r, c in links
        ],
    )


@dataclass
class World:
    run_id: UUID
    evidence: InMemoryEvidenceStore = field(default_factory=InMemoryEvidenceStore)
    claims: InMemoryClaimStore = field(init=False)
    sources: list[SourceRecord] = field(default_factory=list)
    passages: dict[str, list[UUID]] = field(default_factory=dict)  # source key → evidence ids

    def __post_init__(self) -> None:
        self.claims = InMemoryClaimStore(evidence=self.evidence)

    async def source(
        self,
        key: str,
        url: str,
        *,
        title: str | None = "Title",
        status: SourceStatus = SourceStatus.FETCHED,
        kind: SourceKind = SourceKind.PRIMARY,
        published_at: datetime | None = datetime(2026, 1, 15, tzinfo=UTC),
        passages: int = 2,
        **kw: Any,
    ) -> SourceRecord:
        method = ExtractionMethod.SNIPPET if status == SourceStatus.SNIPPET_ONLY else None
        src_in = SourceIn(
            url=url,
            title=title,
            provider="fake",
            query="q",
            status=status,
            kind=kind,
            trust_reason="test",
            published_at=published_at,
            date_reason="page metadata" if published_at else "unknown: no date found",
            retrieved_at=NOW,
            content_hash=text_hash(url),
            extraction_method=method or ExtractionMethod.HTML,
            **kw,
        )
        rec, _ = await self.evidence.add_source(self.run_id, src_in)
        texts = [f"{key} passage {i} {uuid.uuid4()}" for i in range(passages)]
        ids = await self.evidence.add_passages(
            self.run_id,
            rec.id,
            "t1",
            [
                PassageIn(locator=f"p{i}", text=t, passage_hash=text_hash(t))
                for i, t in enumerate(texts)
            ],
        )
        self.sources.append(rec)
        self.passages[key] = ids
        return rec

    def ev(self, key: str, i: int = 0) -> UUID:
        return self.passages[key][i]

    async def add(self, *claims: ClaimIn) -> list[ClaimRecord]:
        return await self.claims.add_claims(self.run_id, list(claims))

    def state(self, make_state: Any, status: RunStatus = RunStatus.WRITING, **kw: Any) -> RunState:
        plan = plan_of(subtask("t1", "q one"), subtask("t2", "q two"))
        base: dict[str, Any] = {
            "run_id": self.run_id,
            "status": status,
            "plan": plan,
            "task_status": {t.id: TaskStatus.DONE for t in plan.subtasks},
            "source_ids": [s.id for s in self.sources],
            "evidence_ids": [e for ids in self.passages.values() for e in ids],
            "started_at": datetime.now(UTC),
        }
        base.update(kw)
        return make_state(**base)

    def deps(
        self, llm: FakeProvider, store: InMemoryRunStore | None = None, **kw: Any
    ) -> GraphDeps:
        return GraphDeps(
            llm=llm,
            store=store or InMemoryRunStore(),
            evidence=self.evidence,
            claims=self.claims,
            reports=self.claims,
            **kw,
        )


async def standard_world(run_id: UUID) -> World:
    """Two fetched sources, one snippet-only source and five claims:
    C1 SUPPORTED (a), C2 SUPPORTED (b, + context a), C3 CONTRADICTED (a vs b, with conditions),
    C4 INSUFFICIENT (snippet c), C5 UNVERIFIED (no links)."""
    w = World(run_id)
    await w.source("a", "https://a.test/datasheet", title="Datasheet A")
    await w.source(
        "b",
        "https://b.test/blog/post",
        title="Blog B",
        kind=SourceKind.SECONDARY,
        published_at=None,
    )
    await w.source(
        "c", "https://c.test/x", title="Snippet C", status=SourceStatus.SNIPPET_ONLY, passages=1
    )
    await w.add(
        claim("A runs at 240 MHz", Verdict.SUPPORTED, supports(w.ev("a"))),
        claim(
            "B uses 2 MB of SRAM",
            Verdict.SUPPORTED,
            supports(w.ev("b")),
            context(w.ev("a", 1)),
            task="t2",
        ),
        claim(
            "Inference takes 12 ms",
            Verdict.CONTRADICTED,
            supports(w.ev("a", 1), "at 240 MHz"),
            contradicts(w.ev("b", 1), "2023 firmware"),
            task="t2",
        ),
        claim(
            "C is the fastest",
            Verdict.INSUFFICIENT,
            supports(w.ev("c")),
            reason_code="snippet_only",
        ),
        claim("D costs 5 USD", Verdict.UNVERIFIED, reason_code="verifier_error"),
    )
    return w
