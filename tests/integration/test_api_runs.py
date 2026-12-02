from collections.abc import AsyncIterator

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import Run
from app.main import attach_state, create_app

pytestmark = pytest.mark.db

ALICE = {"X-API-Key": "key-alice"}
BOB = {"X-API-Key": "key-bob"}
BODY = {"topic": "Edge AI comparison", "language": "tr", "limits": {"max_tasks": 6}}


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


async def _run_count(sm: async_sessionmaker[AsyncSession]) -> int:
    async with sm() as s:
        return (await s.execute(select(func.count()).select_from(Run))).scalar_one()


async def test_t01_fr01_valid_request_returns_run_id(client: httpx.AsyncClient) -> None:
    resp = await client.post("/v1/runs", json=BODY, headers=ALICE)
    assert resp.status_code == 202
    data = resp.json()
    assert data["status"] == "QUEUED" and data["run_id"]
    assert resp.headers["X-Request-ID"]


@pytest.mark.parametrize(
    "body",
    [
        {"topic": ""},
        {"topic": "   "},
        {"topic": "ok topic", "limits": {"max_tasks": 7}},
        {"topic": "ok topic", "unexpected": True},
        {"language": "tr"},
    ],
    ids=["empty", "blank", "limit-too-high", "extra-field", "missing-topic"],
)
async def test_t01_fr01_invalid_input_returns_422(
    client: httpx.AsyncClient, body: dict[str, object]
) -> None:
    resp = await client.post("/v1/runs", json=body, headers=ALICE)
    assert resp.status_code == 422
    err = resp.json()
    assert err["error"]["code"] == "validation_error"
    assert err["request_id"]
    assert "Traceback" not in resp.text


async def test_requests_without_valid_key_are_401(client: httpx.AsyncClient) -> None:
    assert (await client.post("/v1/runs", json=BODY)).status_code == 401
    resp = await client.post("/v1/runs", json=BODY, headers={"X-API-Key": "wrong"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "unauthorized"


async def test_t01_or05_same_key_same_payload_returns_same_run(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    headers = ALICE | {"Idempotency-Key": "abc-1"}
    first = await client.post("/v1/runs", json=BODY, headers=headers)
    second = await client.post("/v1/runs", json=BODY, headers=headers)
    assert first.status_code == second.status_code == 202
    assert first.json()["run_id"] == second.json()["run_id"]
    assert await _run_count(sessionmaker) == 1


async def test_t01_or05_same_key_different_payload_returns_409(client: httpx.AsyncClient) -> None:
    headers = ALICE | {"Idempotency-Key": "abc-2"}
    assert (await client.post("/v1/runs", json=BODY, headers=headers)).status_code == 202
    other = BODY | {"topic": "Something else entirely"}
    resp = await client.post("/v1/runs", json=other, headers=headers)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "idempotency_conflict"


async def test_or05_idempotency_keys_are_scoped_per_owner(client: httpx.AsyncClient) -> None:
    a = await client.post("/v1/runs", json=BODY, headers=ALICE | {"Idempotency-Key": "k"})
    b = await client.post("/v1/runs", json=BODY, headers=BOB | {"Idempotency-Key": "k"})
    assert a.json()["run_id"] != b.json()["run_id"]


async def test_t10_sec03_other_owner_gets_404(client: httpx.AsyncClient) -> None:
    run_id = (await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"]
    for method, path in [
        ("GET", f"/v1/runs/{run_id}"),
        ("GET", f"/v1/runs/{run_id}/events"),
        ("POST", f"/v1/runs/{run_id}/cancel"),
    ]:
        resp = await client.request(method, path, headers=BOB)
        assert resp.status_code == 404, path
        assert "Edge AI" not in resp.text
    assert (await client.get(f"/v1/runs/{run_id}", headers=ALICE)).status_code == 200


async def test_get_run_returns_state_usage_and_progress(client: httpx.AsyncClient) -> None:
    run_id = (await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"]
    data = (await client.get(f"/v1/runs/{run_id}", headers=ALICE)).json()
    assert data["status"] == "QUEUED"
    assert data["limits"]["max_tasks"] == 6
    assert data["usage"]["llm_calls"] == 0
    assert data["progress"] == {"total": 0}


async def test_fr05_cancel_queued_run_is_immediate_and_idempotent(
    client: httpx.AsyncClient,
) -> None:
    run_id = (await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"]
    first = await client.post(f"/v1/runs/{run_id}/cancel", headers=ALICE)
    second = await client.post(f"/v1/runs/{run_id}/cancel", headers=ALICE)
    assert first.status_code == second.status_code == 202
    assert first.json()["status"] == second.json()["status"] == "CANCELLED"

    page = (await client.get(f"/v1/runs/{run_id}/events", headers=ALICE)).json()
    assert [e["event_type"] for e in page["events"]] == ["run_created", "run_cancelled"]
    assert [e["seq"] for e in page["events"]] == [1, 2]
    assert page["terminal"] is True


async def test_ui02_events_resume_after_last_event_id(client: httpx.AsyncClient) -> None:
    run_id = (await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"]
    await client.post(f"/v1/runs/{run_id}/cancel", headers=ALICE)
    page = (
        await client.get(f"/v1/runs/{run_id}/events", headers=ALICE | {"Last-Event-ID": "1"})
    ).json()
    assert [e["seq"] for e in page["events"]] == [2]


async def test_nfr05_health_endpoints(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health/live")).json() == {"status": "ok"}
    ready = await client.get("/health/ready")
    assert ready.status_code == 200 and ready.json()["db"] == "up"
