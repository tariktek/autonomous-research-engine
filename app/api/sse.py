"""Server-Sent Events for the run event feed (UI-02, T-11).

`GET /v1/runs/{id}/events` with `Accept: text/event-stream` streams the same events the
polling endpoint returns. Each event is

    id: <seq>
    event: <event_type>
    data: {"seq": ..., "event_type": ..., "payload": {...}, "created_at": ...}

The stream polls PostgreSQL (the single source of truth, no pub/sub) every `poll_seconds`,
starts after `Last-Event-ID` (or `?after=`), sends a `: keep-alive` comment when nothing was
sent for `keepalive_seconds`, and ends once the run is terminal and every event up to the end
was delivered. A client that reconnects with the last id it saw gets only later events
(seq is gap-free per run and commits in order, see `repo.append_event`).

Resource bounds (Sprint 3 security review M4): a stream ends after `max_seconds` even if the run
is not terminal (the client reconnects with Last-Event-ID and loses nothing), and
`StreamLimiter` caps open streams per owner and per API process, so idle streams on a stuck run
cannot hold the DB pool. Over the cap the request gets 429 before the stream starts.
"""

import asyncio
import logging
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from fastapi import Request

from app.schemas.runs import EventOut

log = logging.getLogger(__name__)

PollFn = Callable[[int, int], Awaitable[tuple[list[EventOut], bool]]]
DisconnectFn = Callable[[], Awaitable[bool]]


@dataclass(frozen=True)
class SseSettings:
    poll_seconds: float = 0.5
    keepalive_seconds: float = 15.0
    batch: int = 200  # events per DB read; a full batch is followed by another read at once
    retry_ms: int = 2000  # reconnect delay hint for EventSource clients
    max_seconds: float = 600.0  # one connection's lifetime; the client then reconnects
    max_streams: int = 50  # open streams per API process
    max_streams_per_owner: int = 3


@dataclass
class StreamLimiter:
    """Counts open SSE streams (single event loop, so no lock is needed)."""

    max_streams: int
    max_per_owner: int
    open: Counter[str] = field(default_factory=Counter)

    def try_acquire(self, owner_id: str) -> bool:
        if self.open.total() >= self.max_streams or self.open[owner_id] >= self.max_per_owner:
            return False
        self.open[owner_id] += 1
        return True

    def release(self, owner_id: str) -> None:
        self.open[owner_id] -= 1
        if self.open[owner_id] <= 0:
            del self.open[owner_id]


def stream_limiter(request: Request) -> StreamLimiter:
    limiter = getattr(request.app.state, "sse_limiter", None)
    if not isinstance(limiter, StreamLimiter):
        cfg = sse_settings(request)
        limiter = StreamLimiter(cfg.max_streams, cfg.max_streams_per_owner)
        request.app.state.sse_limiter = limiter
    return limiter


async def limited(
    stream: AsyncIterator[str], limiter: StreamLimiter, owner_id: str
) -> AsyncIterator[str]:
    """Release the owner's slot however the stream ends (done, disconnect, error)."""
    try:
        async for chunk in stream:
            yield chunk
    finally:
        limiter.release(owner_id)


def sse_settings(request: Request) -> SseSettings:
    """Overridable per app (`app.state.sse = SseSettings(...)`), e.g. shorter intervals in
    tests."""
    cfg = getattr(request.app.state, "sse", None)
    return cfg if isinstance(cfg, SseSettings) else SseSettings()


def wants_event_stream(request: Request) -> bool:
    return "text/event-stream" in request.headers.get("accept", "").lower()


def format_event(event: EventOut) -> str:
    # JSON never contains a raw newline; the event name is an internal identifier, but strip
    # line breaks anyway so a field can never be split into a forged one.
    name = event.event_type.replace("\r", "").replace("\n", "")
    return f"id: {event.seq}\nevent: {name}\ndata: {event.model_dump_json()}\n\n"


KEEPALIVE = ": keep-alive\n\n"


async def event_stream(
    poll: PollFn, after: int, is_disconnected: DisconnectFn, cfg: SseSettings
) -> AsyncIterator[str]:
    yield f"retry: {cfg.retry_ms}\n\n"
    last_sent = time.monotonic()
    ends_at = last_sent + cfg.max_seconds
    while True:
        if await is_disconnected() or time.monotonic() >= ends_at:
            return
        try:
            events, terminal = await poll(after, cfg.batch)
        except Exception:
            # Headers are already sent: end the stream quietly; the client reconnects with
            # Last-Event-ID and loses nothing. No internals reach the client.
            log.exception("event stream poll failed")
            return
        for event in events:
            yield format_event(event)
            after = event.seq
        now = time.monotonic()
        if events:
            last_sent = now
        if len(events) >= cfg.batch:
            continue  # more may be waiting; read again without sleeping
        if terminal:
            return
        if now - last_sent >= cfg.keepalive_seconds:
            yield KEEPALIVE
            last_sent = now
        await asyncio.sleep(cfg.poll_seconds)
