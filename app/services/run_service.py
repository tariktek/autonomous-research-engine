"""Run use-cases behind the REST API (FR-01, FR-03, FR-05, OR-05)."""

import base64
import binascii
import hashlib
import json
from collections import Counter
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import repository as repo
from app.db.models import Idempotency, Run
from app.schemas.common import RunStatus, Usage
from app.schemas.evidence import (
    EvidenceOut,
    EvidencePage,
    ExtractionMethod,
    SourceKind,
    SourceOut,
    SourceStatus,
)
from app.schemas.runs import (
    EventOut,
    EventPage,
    RunAccepted,
    RunCreate,
    RunDetail,
    RunLimits,
    TaskOut,
)


class NotFound(Exception):
    pass


class IdempotencyConflict(Exception):
    pass


class InvalidCursor(ValueError):
    pass


_CURSOR_PREFIX = "ev1:"
_BIGINT_MAX = 2**63 - 1


def encode_cursor(ordinal: int) -> str:
    """Opaque pagination cursor for the evidence list (keyset on evidence.ordinal)."""
    return base64.urlsafe_b64encode(f"{_CURSOR_PREFIX}{ordinal}".encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
        raise InvalidCursor(cursor) from exc
    digits = raw.removeprefix(_CURSOR_PREFIX)
    if not raw.startswith(_CURSOR_PREFIX) or not digits.isdigit() or len(digits) > 19:
        raise InvalidCursor(cursor)
    value = int(digits)
    if value > _BIGINT_MAX:  # would overflow the BIGINT bind parameter → 500 instead of 422
        raise InvalidCursor(cursor)
    return value


def request_hash(body: RunCreate) -> str:
    canonical = json.dumps(body.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class RunService:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker

    async def create(
        self, owner_id: str, body: RunCreate, idempotency_key: str | None
    ) -> RunAccepted:
        digest = request_hash(body)
        if idempotency_key:
            existing = await self._replay(owner_id, idempotency_key, digest)
            if existing is not None:
                return existing
        try:
            async with self._sm.begin() as s:
                run = Run(
                    owner_id=owner_id,
                    topic=body.topic,
                    language=body.language,
                    scope=body.scope,
                    source_preferences=body.source_preferences,
                    status=RunStatus.QUEUED.value,
                    limits_json=body.limits.model_dump(mode="json"),
                    usage_json=Usage().model_dump(mode="json"),
                    errors_json=[],
                )
                s.add(run)
                await s.flush()
                if idempotency_key:
                    s.add(
                        Idempotency(
                            owner_id=owner_id,
                            key=idempotency_key,
                            request_hash=digest,
                            run_id=run.id,
                        )
                    )
                    await s.flush()
                await repo.append_event(s, run.id, "run_created", {"topic_chars": len(body.topic)})
                return RunAccepted(run_id=run.id, status=RunStatus.QUEUED)
        except IntegrityError:
            # Lost a race with a concurrent request using the same key.
            if not idempotency_key:
                raise
            existing = await self._replay(owner_id, idempotency_key, digest)
            if existing is None:
                raise
            return existing

    async def _replay(self, owner_id: str, key: str, digest: str) -> RunAccepted | None:
        async with self._sm() as s:
            record = await repo.get_idempotency(s, owner_id, key)
            if record is None:
                return None
            if record.request_hash != digest:
                raise IdempotencyConflict(key)
            run = await s.get(Run, record.run_id)
            assert run is not None
            return RunAccepted(run_id=run.id, status=RunStatus(run.status))

    async def get(self, owner_id: str, run_id: UUID) -> RunDetail:
        async with self._sm() as s:
            run = await repo.get_owned_run(s, owner_id, run_id)
            if run is None:
                raise NotFound(str(run_id))
            tasks = await repo.list_tasks(s, run_id)
        counts = Counter(t.status for t in tasks)
        return RunDetail(
            run_id=run.id,
            topic=run.topic,
            language=run.language,
            status=RunStatus(run.status),
            limits=RunLimits.model_validate(run.limits_json),
            usage=Usage.model_validate(run.usage_json),
            progress={"total": len(tasks), **counts},
            tasks=[TaskOut(id=t.task_key, question=t.question, status=t.status) for t in tasks],
            partial_reason=run.partial_reason,
            errors=list(run.errors_json),
            cancel_requested=run.cancel_requested,
            created_at=run.created_at,
            updated_at=run.updated_at,
        )

    async def cancel(self, owner_id: str, run_id: UUID) -> RunAccepted:
        """Idempotent cancel (FR-05). A queued run nobody holds is cancelled immediately;
        a running one is flagged and the worker stops before its next node."""
        async with self._sm.begin() as s:
            run = (
                await s.execute(
                    select(Run).where(Run.id == run_id, Run.owner_id == owner_id).with_for_update()
                )
            ).scalar_one_or_none()
            if run is None:
                raise NotFound(str(run_id))
            status = RunStatus(run.status)
            if status.is_terminal:
                return RunAccepted(run_id=run.id, status=status)
            if status == RunStatus.QUEUED and run.lease_owner is None:
                run.status = RunStatus.CANCELLED.value
                run.cancel_requested = True
                run.state_version += 1
                await repo.append_event(s, run.id, "run_cancelled", {"at_node": None})
                return RunAccepted(run_id=run.id, status=RunStatus.CANCELLED)
            if not run.cancel_requested:
                run.cancel_requested = True
                await repo.append_event(s, run.id, "cancel_requested", {})
            return RunAccepted(run_id=run.id, status=status)

    async def events(self, owner_id: str, run_id: UUID, after: int, limit: int) -> EventPage:
        async with self._sm() as s:
            run = await repo.get_owned_run(s, owner_id, run_id)
            if run is None:
                raise NotFound(str(run_id))
            rows = await repo.list_events(s, run_id, after, limit)
        events = [
            EventOut(seq=e.seq, event_type=e.event_type, payload=e.payload, created_at=e.created_at)
            for e in rows
        ]
        return EventPage(
            run_id=run_id,
            events=events,
            next_after=events[-1].seq if events else after,
            terminal=RunStatus(run.status).is_terminal,
        )

    async def evidence(
        self,
        owner_id: str,
        run_id: UUID,
        cursor: str | None,
        limit: int,
        task_key: str | None = None,
    ) -> EvidencePage:
        """Paginated evidence of a run, each item with its source (SRS §07, EV-02)."""
        after = decode_cursor(cursor) if cursor else 0
        async with self._sm() as s:
            if await repo.get_owned_run(s, owner_id, run_id) is None:
                raise NotFound(str(run_id))
            rows = await repo.list_evidence_page(s, run_id, after, limit + 1, task_key)
        more = len(rows) > limit
        rows = rows[:limit]
        items = [
            EvidenceOut(
                id=ev.id,
                task_key=ev.task_key,
                passage=ev.passage,
                locator=ev.locator,
                passage_hash=ev.passage_hash,
                extraction_method=ExtractionMethod(ev.extraction_method),
                retrieved_at=ev.retrieved_at,
                source=SourceOut(
                    id=src.id,
                    url=src.url,
                    final_url=src.final_url,
                    title=src.title,
                    status=SourceStatus(src.status),
                    kind=SourceKind(src.kind),
                    trust_reason=src.trust_reason,
                    published_at=src.published_at,
                    date_reason=src.date_reason,
                    retrieved_at=src.retrieved_at,
                ),
            )
            for ev, src in rows
        ]
        return EvidencePage(
            run_id=run_id,
            items=items,
            next_cursor=encode_cursor(rows[-1][0].ordinal) if more else None,
        )
