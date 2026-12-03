"""SSE event stream on GET /v1/runs/{id}/events (UI-02, T-11)."""

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.sse import SseSettings, StreamLimiter, event_stream, format_event
from app.config import Settings
from app.db import repository as repo
from app.db.models import Run
from app.main import attach_state, create_app
from app.schemas.runs import EventOut

ALICE = {"X-API-Key": "key-alice"}
BOB = {"X-API-Key": "key-bob"}
SSE = {"Accept": "text/event-stream"}
BODY = {"topic": "Edge AI comparison", "language": "en"}

FAST = SseSettings(poll_seconds=0.02, keepalive_seconds=0.1, batch=3)


@dataclass
class Frame:
    fields: dict[str, str] = field(default_factory=dict)
    comments: list[str] = field(default_factory=list)


def parse_sse(text: str) -> list[Frame]:
    frames: list[Frame] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        frame = Frame()
        for line in block.split("\n"):
            if line.startswith(":"):
                frame.comments.append(line[1:].strip())
            else:
                name, _, value = line.partition(":")
                frame.fields[name] = value.removeprefix(" ")
        frames.append(frame)
    return frames


def events_of(frames: list[Frame]) -> list[Frame]:
    return [f for f in frames if "id" in f.fields]


@pytest.fixture
async def app(test_settings: Settings, engine: AsyncEngine) -> FastAPI:
    application = create_app(test_settings, manage_engine=False)
    attach_state(application, test_settings, engine)
    application.state.sse = FAST
    return application


@pytest.fixture
async def client(
    app: FastAPI, sessionmaker: async_sessionmaker[AsyncSession]
) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


async def _new_run(client: httpx.AsyncClient) -> uuid.UUID:
    return uuid.UUID((await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"])


async def _emit(sm: async_sessionmaker[AsyncSession], run_id: uuid.UUID, *types: str) -> None:
    async with sm.begin() as s:
        for t in types:
            await repo.append_event(s, run_id, t, {"note": t})


async def _finish(
    sm: async_sessionmaker[AsyncSession], run_id: uuid.UUID, status: str = "PARTIAL"
) -> None:
    """Terminal status and the final event commit together, as the worker does."""
    async with sm.begin() as s:
        await s.execute(update(Run).where(Run.id == run_id).values(status=status))
        await repo.append_event(s, run_id, "run_finished", {"status": status})


# ------------------------------------------------------------------- ASGI transport


@pytest.mark.db
async def test_m4_sse_over_the_owner_stream_limit_is_429(
    app: FastAPI, client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client)
    await _finish(sessionmaker, run_id)
    limiter = StreamLimiter(max_streams=10, max_per_owner=1)
    app.state.sse_limiter = limiter
    assert limiter.try_acquire("alice")  # one stream already open
    resp = await client.get(f"/v1/runs/{run_id}/events", headers=ALICE | SSE)
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "rate_limited"
    # JSON polling is not limited, and the slot is back once the open stream ends.
    assert (await client.get(f"/v1/runs/{run_id}/events", headers=ALICE)).status_code == 200
    limiter.release("alice")
    resp = await client.get(f"/v1/runs/{run_id}/events", headers=ALICE | SSE)
    assert resp.status_code == 200 and "run_finished" in resp.text
    assert limiter.open.total() == 0  # released when the stream finished


@pytest.mark.db
async def test_l4_event_cursor_above_int64_is_422(client: httpx.AsyncClient) -> None:
    run_id = await _new_run(client)
    too_big = str(2**63)
    resp = await client.get(f"/v1/runs/{run_id}/events", params={"after": too_big}, headers=ALICE)
    assert resp.status_code == 422
    resp = await client.get(
        f"/v1/runs/{run_id}/events", headers=ALICE | SSE | {"Last-Event-ID": too_big}
    )
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "validation_error"


@pytest.mark.db
async def test_t11_ui02_sse_delivers_events_in_order_with_ids(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client)
    await _emit(sessionmaker, run_id, "run_started", "node_started", "node_finished", "a", "b")
    await _finish(sessionmaker, run_id)

    resp = await client.get(f"/v1/runs/{run_id}/events", headers=ALICE | SSE)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    frames = parse_sse(resp.text)
    assert frames[0].fields == {"retry": str(FAST.retry_ms)}
    events = events_of(frames)
    # 7 events with batch=3 → three reads, still one ordered gap-free stream.
    assert [int(f.fields["id"]) for f in events] == list(range(1, 8))
    assert [f.fields["event"] for f in events] == [
        "run_created",
        "run_started",
        "node_started",
        "node_finished",
        "a",
        "b",
        "run_finished",
    ]
    data = [json.loads(f.fields["data"]) for f in events]
    assert [d["seq"] for d in data] == list(range(1, 8))
    assert data[-1]["event_type"] == "run_finished" and data[-1]["payload"] == {"status": "PARTIAL"}
    assert all(datetime.fromisoformat(d["created_at"]).tzinfo is not None for d in data)


@pytest.mark.db
async def test_t11_ui02_sse_reconnect_with_last_event_id_gets_only_later_events(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client)
    await _emit(sessionmaker, run_id, "a", "b", "c")
    await _finish(sessionmaker, run_id)
    url = f"/v1/runs/{run_id}/events"

    resumed = await client.get(url, headers=ALICE | SSE | {"Last-Event-ID": "3"})
    assert [int(f.fields["id"]) for f in events_of(parse_sse(resumed.text))] == [4, 5]

    via_query = await client.get(url, params={"after": "4"}, headers=ALICE | SSE)
    assert [f.fields["event"] for f in events_of(parse_sse(via_query.text))] == ["run_finished"]

    # Last-Event-ID wins over ?after; nothing left → the stream ends without events.
    done = await client.get(
        url, params={"after": "1"}, headers=ALICE | SSE | {"Last-Event-ID": "5"}
    )
    assert done.status_code == 200 and events_of(parse_sse(done.text)) == []


@pytest.mark.db
async def test_t11_ui02_sse_follows_live_run_until_run_finished(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client)

    async def worker() -> None:
        await asyncio.sleep(0.15)
        await _emit(sessionmaker, run_id, "run_started")
        await asyncio.sleep(0.15)
        await _emit(sessionmaker, run_id, "node_started")
        await asyncio.sleep(0.15)
        await _finish(sessionmaker, run_id, "COMPLETED")

    task = asyncio.create_task(worker())
    resp = await asyncio.wait_for(
        client.get(f"/v1/runs/{run_id}/events", headers=ALICE | SSE), timeout=10
    )
    await task
    frames = parse_sse(resp.text)
    assert [f.fields["event"] for f in events_of(frames)] == [
        "run_created",
        "run_started",
        "node_started",
        "run_finished",
    ]
    # ~0.45 s of waiting with keepalive_seconds=0.1 → at least one keep-alive comment.
    assert any("keep-alive" in f.comments for f in frames)


@pytest.mark.db
async def test_t11_ui02_sse_terminal_run_without_run_finished_still_ends(
    client: httpx.AsyncClient,
) -> None:
    run_id = await _new_run(client)
    await client.post(f"/v1/runs/{run_id}/cancel", headers=ALICE)
    resp = await asyncio.wait_for(
        client.get(f"/v1/runs/{run_id}/events", headers=ALICE | SSE), timeout=10
    )
    assert [f.fields["event"] for f in events_of(parse_sse(resp.text))] == [
        "run_created",
        "run_cancelled",
    ]


@pytest.mark.db
async def test_t11_t10_sse_foreign_or_unknown_run_is_404(client: httpx.AsyncClient) -> None:
    run_id = await _new_run(client)
    for headers, rid in ((BOB, run_id), (ALICE, uuid.uuid4())):
        resp = await client.get(f"/v1/runs/{rid}/events", headers=headers | SSE)
        assert resp.status_code == 404
        assert resp.headers["content-type"].startswith("application/json")
        body = resp.json()
        assert body["error"] == {"code": "not_found", "message": "run not found"}
        assert body["request_id"]
    assert (await client.get(f"/v1/runs/{run_id}/events", headers=SSE)).status_code == 401


@pytest.mark.db
async def test_t11_ui02_polling_json_unchanged_without_sse_accept(
    client: httpx.AsyncClient,
) -> None:
    run_id = await _new_run(client)
    resp = await client.get(
        f"/v1/runs/{run_id}/events", headers=ALICE | {"Accept": "application/json"}
    )
    assert resp.headers["content-type"] == "application/json"
    assert resp.json()["events"][0]["event_type"] == "run_created"
    assert resp.json()["terminal"] is False


# ------------------------------------------------------------------- real HTTP server


@contextlib.asynccontextmanager
async def _serve(app: FastAPI) -> AsyncIterator[str]:
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="off")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(200):
            if server.started:
                break
            await asyncio.sleep(0.02)
        assert server.started, "uvicorn did not start"
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=10)


@pytest.mark.db
async def test_t11_ui02_sse_streams_incrementally_and_stops_on_disconnect(
    app: FastAPI, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    """Over real HTTP: events arrive while the run is still active, and after the client
    disconnects the server stops polling the database."""
    service = app.state.run_service
    polls = 0
    original = service.poll_events

    async def counting_poll(run_id: uuid.UUID, after: int, limit: int):  # type: ignore[no-untyped-def]
        nonlocal polls
        polls += 1
        return await original(run_id, after, limit)

    service.poll_events = counting_poll
    async with _serve(app) as base, httpx.AsyncClient(base_url=base, timeout=10) as c:
        run_id = await _new_run(c)
        async with c.stream("GET", f"/v1/runs/{run_id}/events", headers=ALICE | SSE) as resp:
            assert resp.status_code == 200
            seen: list[str] = []
            buffer = ""
            async for chunk in resp.aiter_text():
                buffer += chunk
                seen = [f.fields["event"] for f in events_of(parse_sse(buffer))]
                if seen == ["run_created"]:
                    await _emit(sessionmaker, run_id, "run_started")
                if "run_started" in seen:
                    break  # the run is still active: the server would stream forever
        assert seen == ["run_created", "run_started"]
        await asyncio.sleep(0.3)
        after_disconnect = polls
        await asyncio.sleep(0.3)
        assert polls == after_disconnect, "server kept polling after the client disconnected"


# ------------------------------------------------------------------- generator unit


def _ev(seq: int, kind: str = "x") -> EventOut:
    return EventOut(
        seq=seq, event_type=kind, payload={}, created_at=datetime(2026, 12, 3, tzinfo=UTC)
    )


async def _collect(gen: AsyncIterator[str]) -> list[str]:
    return [chunk async for chunk in gen]


async def test_t11_sse_generator_stops_when_client_disconnects() -> None:
    calls: list[int] = []

    async def poll(after: int, limit: int) -> tuple[list[EventOut], bool]:
        calls.append(after)
        return [_ev(after + 1)], False

    checks = iter([False, False, True])

    async def disconnected() -> bool:
        return next(checks)

    out = await asyncio.wait_for(_collect(event_stream(poll, 0, disconnected, FAST)), 5)
    assert calls == [0, 1]
    assert [c for c in out if c.startswith("id:")] == [format_event(_ev(1)), format_event(_ev(2))]


async def test_t11_sse_generator_ends_quietly_on_poll_error() -> None:
    async def poll(after: int, limit: int) -> tuple[list[EventOut], bool]:
        raise RuntimeError("db down: secret detail")

    async def connected() -> bool:
        return False

    out = await asyncio.wait_for(_collect(event_stream(poll, 0, connected, FAST)), 5)
    assert out == [f"retry: {FAST.retry_ms}\n\n"]


async def test_t11_sse_event_name_cannot_inject_fields() -> None:
    frame = format_event(_ev(7, "evil\nid: 999\r\ndata: x"))
    assert frame.count("\n") == 4 and frame.endswith("\n\n")
    assert frame.startswith("id: 7\nevent: evilid: 999data: x\ndata: ")
