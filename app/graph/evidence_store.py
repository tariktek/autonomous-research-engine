"""Evidence persistence port (EV-01, EV-02) and its in-memory reference implementation.

The Postgres implementation (app/services/evidence_store.py) must keep the same semantics, which
the shared contract tests in tests/unit/test_evidence_store_contract.py pin down:

- `add_source` dedups within a run by normalized URL (requested, final or canonical) and by
  content hash. A duplicate returns the existing record with `created=False`. The one exception:
  if the existing record is not FETCHED and the new one is, the existing row is upgraded in place
  (same id) so a later full fetch replaces an earlier snippet-only or failed attempt.
- `add_passages` dedups by (source_id, passage_hash) and returns ids in input order, existing
  ids for duplicates. Evidence rows copy provenance (content hash, method, dates, trust reason)
  from the source.
- Writes are fenced by the worker lease: a worker that lost the run gets LeaseLost.
"""

import uuid
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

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


class EvidenceStorePort(Protocol):
    async def add_source(self, run_id: UUID, source: SourceIn) -> tuple[SourceRecord, bool]:
        """Insert or dedup a source. Returns (record, created)."""
        ...

    async def add_passages(
        self, run_id: UUID, source_id: UUID, task_key: str, passages: list[PassageIn]
    ) -> list[UUID]:
        """Store passages of a FETCHED source as evidence; returns evidence ids in order."""
        ...

    async def save_task_result(self, run_id: UUID, result: TaskResearchResult) -> None:
        """Persist a finished sub-task so a resumed run skips it."""
        ...

    async def load_task_results(self, run_id: UUID) -> dict[str, TaskResearchResult]: ...

    async def get_evidence(self, run_id: UUID, ids: list[UUID]) -> list[EvidenceRecord]:
        """Return the evidence rows of this run among `ids` (unknown ids are skipped)."""
        ...


def source_keys(source: SourceIn) -> set[str]:
    """Normalized URLs under which a source is considered the same (EV-01)."""
    return {normalize_url(u) for u in (source.url, source.final_url, source.canonical_url) if u}


@dataclass
class InMemoryEvidenceStore:
    sources: dict[UUID, SourceRecord] = field(default_factory=dict)
    evidence: dict[UUID, EvidenceRecord] = field(default_factory=dict)
    task_results: dict[tuple[UUID, str], TaskResearchResult] = field(default_factory=dict)
    lost: set[UUID] = field(default_factory=set)
    url_keys: dict[UUID, set[str]] = field(default_factory=dict)

    def _fence(self, run_id: UUID) -> None:
        if run_id in self.lost:
            raise LeaseLost(str(run_id))

    async def add_source(self, run_id: UUID, source: SourceIn) -> tuple[SourceRecord, bool]:
        self._fence(run_id)
        keys = source_keys(source)
        for rec in self.sources.values():
            if rec.run_id != run_id:
                continue
            same_url = bool(keys & self.url_keys[rec.id])
            same_content = source.content_hash is not None and (
                source.content_hash == rec.content_hash
            )
            if not (same_url or same_content):
                continue
            if rec.status != SourceStatus.FETCHED and source.status == SourceStatus.FETCHED:
                upgraded = SourceRecord(
                    **source.model_dump(),
                    id=rec.id,
                    run_id=run_id,
                    normalized_url=rec.normalized_url,
                )
                self.sources[rec.id] = upgraded
                # Keep the old keys too, so the original URL still dedups onto this record.
                self.url_keys[rec.id] |= keys
                return upgraded, False
            return rec, False
        rec = SourceRecord(
            **source.model_dump(),
            id=uuid.uuid4(),
            run_id=run_id,
            normalized_url=normalize_url(source.url),
        )
        self.sources[rec.id] = rec
        self.url_keys[rec.id] = keys | {rec.normalized_url}
        return rec, True

    async def add_passages(
        self, run_id: UUID, source_id: UUID, task_key: str, passages: list[PassageIn]
    ) -> list[UUID]:
        self._fence(run_id)
        src = self.sources.get(source_id)
        if src is None or src.run_id != run_id:
            raise KeyError(f"unknown source {source_id} for run {run_id}")
        ids: list[UUID] = []
        for p in passages:
            existing = next(
                (
                    e.id
                    for e in self.evidence.values()
                    if e.source_id == source_id and e.passage_hash == p.passage_hash
                ),
                None,
            )
            if existing is not None:
                ids.append(existing)
                continue
            rec = EvidenceRecord(
                id=uuid.uuid4(),
                run_id=run_id,
                source_id=source_id,
                task_key=task_key,
                passage=p.text,
                locator=p.locator,
                passage_hash=p.passage_hash,
                content_hash=src.content_hash,
                extraction_method=src.extraction_method or ExtractionMethod.TEXT,
                retrieved_at=src.retrieved_at,
                published_at=src.published_at,
                trust_reason=src.trust_reason,
            )
            self.evidence[rec.id] = rec
            ids.append(rec.id)
        return ids

    async def save_task_result(self, run_id: UUID, result: TaskResearchResult) -> None:
        self._fence(run_id)
        self.task_results[(run_id, result.task_key)] = result

    async def load_task_results(self, run_id: UUID) -> dict[str, TaskResearchResult]:
        return {k: v for (r, k), v in self.task_results.items() if r == run_id}

    async def get_evidence(self, run_id: UUID, ids: list[UUID]) -> list[EvidenceRecord]:
        return [
            self.evidence[i]
            for i in ids
            if i in self.evidence and self.evidence[i].run_id == run_id
        ]
