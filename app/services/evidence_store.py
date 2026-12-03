"""Postgres implementation of EvidenceStorePort (EV-01, EV-02, OR-02).

Semantics mirror `app.graph.evidence_store.InMemoryEvidenceStore`. Every write runs in one
transaction that

1. fences on the worker lease (`runs.lease_owner == worker_id`, row locked FOR SHARE so the
   lease cannot move before commit) and raises `LeaseLost` otherwise, then
2. takes a per-run advisory lock, so parallel sub-tasks of the same run cannot both insert the
   same source (find-then-insert is serialized) and evidence ordinals commit in order.
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import repository as repo
from app.db.models import Evidence, Source, TaskResult
from app.graph.evidence_store import source_keys
from app.graph.store import LeaseLost
from app.schemas.evidence import (
    EvidenceRecord,
    ExtractionMethod,
    PassageIn,
    SourceIn,
    SourceRecord,
    SourceStatus,
    TaskResearchResult,
)
from app.tools.urls import normalize_url


def _utc(dt: datetime | None) -> datetime | None:
    """Naive datetimes are taken as UTC (all stored times are UTC)."""
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=UTC)


def _source_values(source: SourceIn) -> dict[str, Any]:
    """Column values taken from a submitted source (everything except identity/keys)."""
    return {
        "url": source.url,
        "final_url": source.final_url,
        "canonical_url": source.canonical_url,
        "title": source.title,
        "provider": source.provider,
        "query": source.query,
        "status": source.status.value,
        "kind": source.kind.value,
        "trust_reason": source.trust_reason,
        "published_at": _utc(source.published_at),
        "date_reason": source.date_reason,
        "retrieved_at": _utc(source.retrieved_at),
        "content_type": source.content_type,
        "content_hash": source.content_hash,
        "extraction_method": (
            source.extraction_method.value if source.extraction_method is not None else None
        ),
        "error_code": source.error_code,
    }


def source_record(row: Source) -> SourceRecord:
    return SourceRecord.model_validate(
        {
            "id": row.id,
            "run_id": row.run_id,
            "normalized_url": row.normalized_url,
            "url": row.url,
            "final_url": row.final_url,
            "canonical_url": row.canonical_url,
            "title": row.title,
            "provider": row.provider,
            "query": row.query,
            "status": row.status,
            "kind": row.kind,
            "trust_reason": row.trust_reason,
            "published_at": row.published_at,
            "date_reason": row.date_reason,
            "retrieved_at": row.retrieved_at,
            "content_type": row.content_type,
            "content_hash": row.content_hash,
            "extraction_method": row.extraction_method,
            "error_code": row.error_code,
        }
    )


def evidence_record(row: Evidence) -> EvidenceRecord:
    return EvidenceRecord(
        id=row.id,
        run_id=row.run_id,
        source_id=row.source_id,
        task_key=row.task_key,
        passage=row.passage,
        locator=row.locator,
        passage_hash=row.passage_hash,
        content_hash=row.content_hash,
        extraction_method=ExtractionMethod(row.extraction_method),
        retrieved_at=row.retrieved_at,
        published_at=row.published_at,
        trust_reason=row.trust_reason,
    )


class PgEvidenceStore:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], worker_id: str) -> None:
        self._sm = sessionmaker
        self._worker_id = worker_id

    async def _fenced(self, s: AsyncSession, run_id: UUID) -> None:
        if not await repo.hold_lease(s, run_id, self._worker_id):
            raise LeaseLost(str(run_id))
        await repo.lock_run_evidence(s, run_id)

    async def add_source(self, run_id: UUID, source: SourceIn) -> tuple[SourceRecord, bool]:
        keys = sorted(source_keys(source))
        async with self._sm.begin() as s:
            await self._fenced(s, run_id)
            existing = await repo.find_duplicate_source(s, run_id, keys, source.content_hash)
            if existing is None:
                row = Source(
                    run_id=run_id,
                    normalized_url=normalize_url(source.url),
                    url_keys=keys,
                    **_source_values(source),
                )
                s.add(row)
                await s.flush()
                return source_record(row), True
            if existing.status != SourceStatus.FETCHED and source.status == SourceStatus.FETCHED:
                # Upgrade in place (same id). Keys are unioned, not replaced, so the source stays
                # findable under every URL it was ever seen with — and under its normalized_url,
                # which the (run_id, normalized_url) unique constraint relies on.
                for column, value in _source_values(source).items():
                    setattr(existing, column, value)
                existing.url_keys = sorted({*existing.url_keys, *keys})
                await s.flush()
            return source_record(existing), False

    async def add_passages(
        self, run_id: UUID, source_id: UUID, task_key: str, passages: list[PassageIn]
    ) -> list[UUID]:
        async with self._sm.begin() as s:
            await self._fenced(s, run_id)
            src = (
                await s.execute(
                    select(Source).where(Source.id == source_id, Source.run_id == run_id)
                )
            ).scalar_one_or_none()
            if src is None:
                raise KeyError(f"unknown source {source_id} for run {run_id}")
            if not passages:
                return []
            # First occurrence wins within the batch, as in the reference store.
            unique: dict[str, PassageIn] = {}
            for p in passages:
                unique.setdefault(p.passage_hash, p)
            rows = [
                {
                    "run_id": run_id,
                    "source_id": source_id,
                    "task_key": task_key,
                    "passage": p.text,
                    "locator": p.locator,
                    "passage_hash": p.passage_hash,
                    "content_hash": src.content_hash,
                    "extraction_method": src.extraction_method or ExtractionMethod.TEXT.value,
                    "retrieved_at": src.retrieved_at,
                    "published_at": src.published_at,
                    "trust_reason": src.trust_reason,
                }
                for p in unique.values()
            ]
            await s.execute(
                insert(Evidence)
                .values(rows)
                .on_conflict_do_nothing(index_elements=[Evidence.source_id, Evidence.passage_hash])
            )
            found = await s.execute(
                select(Evidence.passage_hash, Evidence.id).where(
                    Evidence.source_id == source_id,
                    Evidence.passage_hash.in_(list(unique)),
                )
            )
            ids = {passage_hash: ev_id for passage_hash, ev_id in found}
        return [ids[p.passage_hash] for p in passages]

    async def save_task_result(self, run_id: UUID, result: TaskResearchResult) -> None:
        """Upsert by (run_id, task_key, round) into `task_results` (OR-02). Earlier rounds of
        the same task are kept; `tasks.result_json` is no longer written."""
        async with self._sm.begin() as s:
            if not await repo.hold_lease(s, run_id, self._worker_id):
                raise LeaseLost(str(run_id))
            stmt = insert(TaskResult).values(
                run_id=run_id,
                task_key=result.task_key,
                round=result.round,
                result_json=result.model_dump(mode="json"),
            )
            await s.execute(
                stmt.on_conflict_do_update(
                    index_elements=[TaskResult.run_id, TaskResult.task_key, TaskResult.round],
                    set_={"result_json": stmt.excluded.result_json, "created_at": func.now()},
                )
            )

    async def load_task_results(
        self, run_id: UUID, round: int | None = 0
    ) -> dict[str, TaskResearchResult]:
        stmt = (
            select(TaskResult.task_key, TaskResult.result_json)
            .where(TaskResult.run_id == run_id)
            .order_by(TaskResult.round)
        )
        if round is not None:
            stmt = stmt.where(TaskResult.round == round)
        async with self._sm() as s:
            rows = (await s.execute(stmt)).all()
        # Ascending rounds: with round=None a later round overwrites an earlier one per task.
        return {key: TaskResearchResult.model_validate(data) for key, data in rows}

    async def task_results_all_rounds(self, run_id: UUID) -> dict[str, list[TaskResearchResult]]:
        async with self._sm() as s:
            rows = (
                await s.execute(
                    select(TaskResult.task_key, TaskResult.result_json)
                    .where(TaskResult.run_id == run_id)
                    .order_by(TaskResult.task_key, TaskResult.round)
                )
            ).all()
        out: dict[str, list[TaskResearchResult]] = {}
        for key, data in rows:
            out.setdefault(key, []).append(TaskResearchResult.model_validate(data))
        return out

    async def get_sources(self, run_id: UUID, ids: list[UUID]) -> list[SourceRecord]:
        if not ids:
            return []
        async with self._sm() as s:
            rows = (
                (await s.execute(select(Source).where(Source.run_id == run_id, Source.id.in_(ids))))
                .scalars()
                .all()
            )
        by_id = {r.id: r for r in rows}
        return [source_record(by_id[i]) for i in ids if i in by_id]

    async def get_evidence(self, run_id: UUID, ids: list[UUID]) -> list[EvidenceRecord]:
        if not ids:
            return []
        async with self._sm() as s:
            rows = (
                (
                    await s.execute(
                        select(Evidence).where(Evidence.run_id == run_id, Evidence.id.in_(ids))
                    )
                )
                .scalars()
                .all()
            )
        by_id = {r.id: r for r in rows}
        # Input order, like the reference store; unknown / foreign ids are skipped.
        return [evidence_record(by_id[i]) for i in ids if i in by_id]
