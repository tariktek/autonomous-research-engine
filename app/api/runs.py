from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, Query, status
from fastapi.exceptions import RequestValidationError

from app.api.deps import OwnerId, Service
from app.schemas.evidence import EvidencePage
from app.schemas.runs import EventPage, RunAccepted, RunCreate, RunDetail
from app.services.run_service import InvalidCursor

router = APIRouter(prefix="/v1/runs", tags=["runs"])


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


@router.get("/{run_id}/events", response_model=EventPage)
async def list_events(
    run_id: UUID,
    owner_id: OwnerId,
    service: Service,
    after: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    last_event_id: Annotated[int | None, Header(ge=0)] = None,
) -> EventPage:
    """Polling event feed. `Last-Event-ID` takes precedence over `after` (UI-02).
    An SSE variant arrives in Sprint 3."""
    start = last_event_id if last_event_id is not None else after
    return await service.events(owner_id, run_id, start, limit)


@router.get("/{run_id}/evidence", response_model=EvidencePage)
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
