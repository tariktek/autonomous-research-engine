"""Contract for EvidenceStorePort (EV-01, EV-02). Every implementation must pass these.

The `store` fixture is parametrized; the Postgres implementation adds itself to STORE_FACTORIES
in tests/integration/test_evidence_store_pg.py by reusing `check_*` functions below.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.graph.evidence_store import EvidenceStorePort, InMemoryEvidenceStore
from app.graph.store import LeaseLost
from app.schemas.evidence import (
    ExtractionMethod,
    PassageIn,
    SourceIn,
    SourceStatus,
    TaskResearchResult,
)
from app.tools.urls import text_hash

NOW = datetime(2026, 12, 2, tzinfo=UTC)


def make_source(url: str, **kw: object) -> SourceIn:
    base: dict[str, object] = {
        "url": url,
        "provider": "fake",
        "query": "q",
        "status": SourceStatus.FETCHED,
        "trust_reason": "test",
        "date_reason": "unknown",
        "retrieved_at": NOW,
        "content_hash": text_hash(url),
        "extraction_method": ExtractionMethod.HTML,
    }
    base.update(kw)
    return SourceIn.model_validate(base)


def make_passage(text: str, locator: str = "c0") -> PassageIn:
    return PassageIn(locator=locator, text=text, passage_hash=text_hash(text))


# Each check takes (store, run_id) where run_id is a run the store may write to.
Check = Callable[[EvidenceStorePort, UUID], Awaitable[None]]


async def check_t_ev01_same_normalized_url_dedups(store: EvidenceStorePort, run_id: UUID) -> None:
    a, created_a = await store.add_source(
        run_id, make_source("https://Example.com/a/?utm_source=x")
    )
    b, created_b = await store.add_source(
        run_id, make_source("https://example.com/a#frag", content_hash=text_hash("other"))
    )
    assert created_a and not created_b
    assert a.id == b.id


async def check_t_ev01_canonical_or_final_url_dedups(
    store: EvidenceStorePort, run_id: UUID
) -> None:
    a, _ = await store.add_source(
        run_id, make_source("https://news.test/x", canonical_url="https://site.test/article")
    )
    b, created = await store.add_source(
        run_id,
        make_source(
            "https://t.test/redirect",
            final_url="https://site.test/article/",
            content_hash=text_hash("different"),
        ),
    )
    assert not created and a.id == b.id


async def check_t_ev01_same_content_hash_dedups(store: EvidenceStorePort, run_id: UUID) -> None:
    a, _ = await store.add_source(run_id, make_source("https://a.test/1", content_hash="a" * 64))
    b, created = await store.add_source(
        run_id, make_source("https://mirror.test/2", content_hash="a" * 64)
    )
    assert not created and a.id == b.id


async def check_t_ev01_snippet_upgraded_by_fetch(store: EvidenceStorePort, run_id: UUID) -> None:
    snip, _ = await store.add_source(
        run_id,
        make_source(
            "https://a.test/doc",
            status=SourceStatus.SNIPPET_ONLY,
            content_hash=None,
            extraction_method=ExtractionMethod.SNIPPET,
        ),
    )
    full, created = await store.add_source(run_id, make_source("https://a.test/doc"))
    assert not created
    assert full.id == snip.id
    assert full.status == SourceStatus.FETCHED


async def check_t_ev02_passages_dedup_and_keep_order(
    store: EvidenceStorePort, run_id: UUID
) -> None:
    src, _ = await store.add_source(run_id, make_source("https://a.test/p"))
    first = await store.add_passages(
        run_id, src.id, "t1", [make_passage("alpha", "c0"), make_passage("beta", "c1")]
    )
    again = await store.add_passages(
        run_id, src.id, "t2", [make_passage("beta", "c1"), make_passage("gamma", "c2")]
    )
    assert len(set(first)) == 2
    assert again[0] == first[1]
    assert again[1] not in first
    rows = await store.get_evidence(run_id, [*first, again[1], uuid.uuid4()])
    by_id = {r.id: r for r in rows}
    assert len(rows) == 3
    assert by_id[first[0]].passage == "alpha"
    assert by_id[first[0]].locator == "c0"
    assert by_id[first[0]].content_hash == src.content_hash
    assert by_id[first[0]].extraction_method == ExtractionMethod.HTML


async def check_task_results_roundtrip(store: EvidenceStorePort, run_id: UUID) -> None:
    res = TaskResearchResult(task_key="t1", status="DONE", queries=["q"])
    await store.save_task_result(run_id, res)
    await store.save_task_result(run_id, res.model_copy(update={"note": "updated"}))
    loaded = await store.load_task_results(run_id)
    assert set(loaded) == {"t1"}
    assert loaded["t1"].note == "updated"


async def check_t_ev01_upgrade_keeps_old_url_keys(store: EvidenceStorePort, run_id: UUID) -> None:
    # First attempt: requested X, redirected to Y, then failed.
    failed, _ = await store.add_source(
        run_id,
        make_source(
            "https://x.test/start",
            final_url="https://y.test/doc",
            status=SourceStatus.UNREACHABLE,
            content_hash=None,
            extraction_method=None,
        ),
    )
    # Later Y is fetched directly: the record is upgraded and no longer mentions X itself.
    full, _ = await store.add_source(run_id, make_source("https://y.test/doc"))
    assert full.id == failed.id
    again, created = await store.add_source(
        run_id, make_source("https://x.test/start", content_hash=text_hash("x again"))
    )
    assert not created and again.id == failed.id


CHECKS: list[Check] = [
    check_t_ev01_upgrade_keeps_old_url_keys,
    check_t_ev01_same_normalized_url_dedups,
    check_t_ev01_canonical_or_final_url_dedups,
    check_t_ev01_same_content_hash_dedups,
    check_t_ev01_snippet_upgraded_by_fetch,
    check_t_ev02_passages_dedup_and_keep_order,
    check_task_results_roundtrip,
]


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
async def test_in_memory_store_contract(check: Check) -> None:
    await check(InMemoryEvidenceStore(), uuid.uuid4())


async def test_sources_are_scoped_per_run() -> None:
    store = InMemoryEvidenceStore()
    a, _ = await store.add_source(uuid.uuid4(), make_source("https://a.test/x"))
    b, created = await store.add_source(uuid.uuid4(), make_source("https://a.test/x"))
    assert created and a.id != b.id


async def test_writes_fenced_by_lease() -> None:
    store = InMemoryEvidenceStore()
    run_id = uuid.uuid4()
    store.lost.add(run_id)
    with pytest.raises(LeaseLost):
        await store.add_source(run_id, make_source("https://a.test/x"))
