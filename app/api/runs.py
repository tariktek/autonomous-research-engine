from functools import partial
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response, StreamingResponse

from app.api.deps import OwnerId, Service
from app.api.sse import event_stream, limited, sse_settings, stream_limiter, wants_event_stream
from app.schemas.claims import ClaimList
from app.schemas.evidence import EvidenceOut, EvidencePage
from app.schemas.report import ReportOut
from app.schemas.runs import EventPage, RunAccepted, RunCreate, RunDetail
from app.services.run_service import InvalidCursor

router = APIRouter(prefix="/v1/runs", tags=["runs"])

MAX_SEQ = 2**63 - 1  # events.seq is BIGINT; a larger cursor would be a DB error, not a 422

_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"description": "Unknown run or run of another owner (same answer)"}
}


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunAccepted)
async def create_run(
    body: RunCreate,
    owner_id: OwnerId,
    service: Service,
    idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
) -> RunAccepted:
    return await service.create(owner_id, body, idempotency_key)


@router.get("/{run_id}", response_model=RunDetail)
async def get_run(run_id: UUID, owner_id: OwnerId, service: Service) -> RunDetail:
    return await service.get(owner_id, run_id)


@router.post("/{run_id}/cancel", status_code=status.HTTP_202_ACCEPTED, response_model=RunAccepted)
async def cancel_run(run_id: UUID, owner_id: OwnerId, service: Service) -> RunAccepted:
    return await service.cancel(owner_id, run_id)


@router.get(
    "/{run_id}/events",
    response_model=EventPage,
    responses={
        200: {"content": {"text/event-stream": {}}, "description": "Event page or SSE stream"},
        **_NOT_FOUND,
    },
)
async def list_events(
    request: Request,
    run_id: UUID,
    owner_id: OwnerId,
    service: Service,
    after: Annotated[int, Query(ge=0, le=MAX_SEQ)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    last_event_id: Annotated[int | None, Header(ge=0, le=MAX_SEQ)] = None,
) -> EventPage | Response:
    """Run events in `seq` order, after `Last-Event-ID` (takes precedence) or `after` (UI-02).

    With `Accept: text/event-stream` the response is an SSE stream (`id: seq`,
    `event: event_type`, `data: JSON`) that follows the run until it is terminal; otherwise a
    JSON page for polling."""
    start = last_event_id if last_event_id is not None else after
    if not wants_event_stream(request):
        return await service.events(owner_id, run_id, start, limit)
    await service.ensure_owned(owner_id, run_id)  # 404 before the stream starts
    limiter = stream_limiter(request)
    if not limiter.try_acquire(owner_id):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "too many open event streams")
    stream = event_stream(
        partial(service.poll_events, run_id), start, request.is_disconnected, sse_settings(request)
    )
    return StreamingResponse(
        limited(stream, limiter, owner_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{run_id}/evidence", response_model=EvidencePage, responses=_NOT_FOUND)
async def list_evidence(
    run_id: UUID,
    owner_id: OwnerId,
    service: Service,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: Annotated[str | None, Query(max_length=64)] = None,
    task_key: Annotated[str | None, Query(min_length=1, max_length=16)] = None,
) -> EvidencePage:
    """Collected evidence passages with their sources, oldest first (SRS §07, EV-02).
    Pass `next_cursor` back as `cursor` for the next page; it is None on the last page."""
    try:
        return await service.evidence(owner_id, run_id, cursor, limit, task_key)
    except InvalidCursor:
        raise RequestValidationError(
            [{"loc": ("query", "cursor"), "msg": "invalid cursor", "type": "value_error"}]
        ) from None


@router.get("/{run_id}/evidence/{evidence_id}", response_model=EvidenceOut, responses=_NOT_FOUND)
async def get_evidence(
    run_id: UUID, evidence_id: UUID, owner_id: OwnerId, service: Service
) -> EvidenceOut:
    """One evidence passage with its source URL — what a report citation opens (UI-04)."""
    return await service.evidence_item(owner_id, run_id, evidence_id)


@router.get("/{run_id}/claims", response_model=ClaimList, responses=_NOT_FOUND)
async def list_claims(
    run_id: UUID,
    owner_id: OwnerId,
    service: Service,
    include_superseded: bool = False,
) -> ClaimList:
    """Claims with verdicts and evidence links, in extraction order (EV-04, EV-05). Claims of
    a re-researched task from earlier rounds are hidden unless `include_superseded=true`."""
    return await service.claims(owner_id, run_id, include_superseded)


@router.get(
    "/{run_id}/report",
    response_model=ReportOut,
    responses={
        200: {"content": {"text/markdown": {}}, "description": "Report (JSON or Markdown)"},
        409: {"description": "No report yet (`report_not_ready`)"},
        **_NOT_FOUND,
    },
)
async def get_report(
    run_id: UUID,
    owner_id: OwnerId,
    service: Service,
    fmt: Annotated[Literal["json", "markdown"], Query(alias="format")] = "json",
) -> ReportOut | Response:
    """Latest report version (FR-04, UI-03). 409 `report_not_ready` while there is none —
    also for a run that ended (FAILED / CANCELLED) without writing one."""
    report = await service.report(owner_id, run_id)
    if fmt == "markdown":
        return Response(
            content=report.markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"X-Content-Type-Options": "nosniff"},
        )
    return report
