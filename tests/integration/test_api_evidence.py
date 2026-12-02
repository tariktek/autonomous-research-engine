"""GET /v1/runs/{id}/evidence: paginated evidence with sources (SRS §07, EV-02, T-10)."""

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import Run
from app.main import attach_state, create_app
from app.services.evidence_store import PgEvidenceStore
from app.services.run_service import decode_cursor, encode_cursor
from tests.unit.test_evidence_store_contract import make_passage, make_source

pytestmark = pytest.mark.db

ALICE = {"X-API-Key": "key-alice"}
BOB = {"X-API-Key": "key-bob"}
BODY = {"topic": "Edge AI comparison", "language": "en"}
WORKER = "w-api"


@pytest.fixture
async def client(
    test_settings: Settings,
    engine: AsyncEngine,
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(test_settings, manage_engine=False)
    attach_state(app, test_settings, engine)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _new_run(client: httpx.AsyncClient, sm: async_sessionmaker[AsyncSession]) -> str:
    run_id: str = (await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"]
    async with sm.begin() as s:
        await s.execute(update(Run).where(Run.id == uuid.UUID(run_id)).values(lease_owner=WORKER))
    return run_id


async def _seed(
    sm: async_sessionmaker[AsyncSession], run_id: str, per_task: dict[str, int]
) -> list[uuid.UUID]:
    """Store `n` passages per task (one source per task); returns evidence ids in insert order."""
    store = PgEvidenceStore(sm, WORKER)
    rid = uuid.UUID(run_id)
    ids: list[uuid.UUID] = []
    for task_key, n in per_task.items():
        src, _ = await store.add_source(
            rid, make_source(f"https://{task_key}.test/doc", title=f"Doc {task_key}")
        )
        passages = [make_passage(f"{task_key} passage {i}", f"c{i}") for i in range(n)]
        ids += await store.add_passages(rid, src.id, task_key, passages)
    return ids


async def _all_pages(
    client: httpx.AsyncClient, run_id: str, limit: int, **params: str
) -> tuple[list[dict[str, object]], int]:
    items: list[dict[str, object]] = []
    cursor: str | None = None
    pages = 0
    while True:
        query: dict[str, str | int] = {"limit": limit, **params}
        if cursor:
            query["cursor"] = cursor
        resp = await client.get(f"/v1/runs/{run_id}/evidence", params=query, headers=ALICE)
        assert resp.status_code == 200, resp.text
        page = resp.json()
        assert page["run_id"] == run_id
        assert len(page["items"]) <= limit
        items += page["items"]
        pages += 1
        cursor = page["next_cursor"]
        if cursor is None:
            return items, pages


async def test_ev02_evidence_pages_have_no_gaps_or_duplicates(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    ids = await _seed(sessionmaker, run_id, {"t1": 4, "t2": 3})

    items, pages = await _all_pages(client, run_id, limit=3)
    assert [uuid.UUID(str(i["id"])) for i in items] == ids
    assert pages == 3  # 3 + 3 + 1, last page has next_cursor None

    first = items[0]
    assert first["task_key"] == "t1" and first["passage"] == "t1 passage 0"
    assert first["locator"] == "c0" and first["extraction_method"] == "html"
    source = first["source"]
    assert isinstance(source, dict)
    assert source["url"] == "https://t1.test/doc" and source["title"] == "Doc t1"
    assert source["status"] == "FETCHED" and source["kind"] == "UNKNOWN"


async def test_ev02_exact_page_boundary_ends_with_null_cursor(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    await _seed(sessionmaker, run_id, {"t1": 4})
    items, pages = await _all_pages(client, run_id, limit=2)
    assert len(items) == 4 and pages == 2


async def test_ev02_evidence_filtered_by_task_key(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    ids = await _seed(sessionmaker, run_id, {"t1": 2, "t2": 3})
    items, _ = await _all_pages(client, run_id, limit=2, task_key="t2")
    assert [uuid.UUID(str(i["id"])) for i in items] == ids[2:]
    assert {i["task_key"] for i in items} == {"t2"}
    none, _ = await _all_pages(client, run_id, limit=2, task_key="t9")
    assert none == []


async def test_ev02_run_without_evidence_returns_empty_page(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    resp = await client.get(f"/v1/runs/{run_id}/evidence", headers=ALICE)
    assert resp.status_code == 200
    assert resp.json() == {"run_id": run_id, "items": [], "next_cursor": None}


async def test_t10_sec03_evidence_of_other_owner_or_unknown_run_is_404(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    await _seed(sessionmaker, run_id, {"t1": 1})
    foreign = await client.get(f"/v1/runs/{run_id}/evidence", headers=BOB)
    missing = await client.get(f"/v1/runs/{uuid.uuid4()}/evidence", headers=ALICE)
    for resp in (foreign, missing):
        assert resp.status_code == 404
        body = resp.json()
        assert body["error"] == {"code": "not_found", "message": "run not found"}
        assert body["request_id"]
        assert "t1 passage" not in resp.text
    assert (await client.get(f"/v1/runs/{run_id}/evidence")).status_code == 401


@pytest.mark.parametrize(
    "params",
    [
        {"cursor": "not-a-cursor!"},
        {"cursor": "MTIz"},  # base64 of "123" without the cursor prefix
        {"cursor": encode_cursor(1)[:-2] + "@@"},
        {"cursor": encode_cursor(2**63)},  # 19 digits but above BIGINT max (was a 500)
        {"limit": "0"},
        {"limit": "201"},
    ],
    ids=["garbage", "no-prefix", "bad-chars", "above-int64", "limit-0", "limit-201"],
)
async def test_ev02_invalid_cursor_or_limit_returns_422(
    client: httpx.AsyncClient,
    sessionmaker: async_sessionmaker[AsyncSession],
    params: dict[str, str],
) -> None:
    run_id = await _new_run(client, sessionmaker)
    resp = await client.get(f"/v1/runs/{run_id}/evidence", params=params, headers=ALICE)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "validation_error"
    assert body["request_id"]
    assert "Traceback" not in resp.text


def test_cursor_roundtrip() -> None:
    for n in (0, 1, 42, 2**62):
        assert decode_cursor(encode_cursor(n)) == n
