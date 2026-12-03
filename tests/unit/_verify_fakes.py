"""Shared builders for the claim extractor / verifier tests: seeded evidence, scripted LLM output
and a VERIFYING state."""

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from app.graph.claim_store import InMemoryClaimStore
from app.graph.deps import AnalysisConfig, GraphDeps
from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.store import InMemoryRunStore
from app.llm.base import LLMResult
from app.llm.fake import FakeProvider
from app.schemas.common import RunStatus, TaskStatus
from app.schemas.evidence import (
    ExtractionMethod,
    PassageIn,
    SourceIn,
    SourceStatus,
    TaskResearchResult,
)
from app.schemas.plan import ResearchPlan, SubTask
from app.tools.urls import text_hash


def task(tid: str) -> SubTask:
    return SubTask(
        id=tid,
        question=f"How much power does the chip draw in {tid}?",
        search_queries=[f"{tid} power"],
        done_criteria="numbers with conditions",
        expected_output="table rows",
    )


def plan(*ids: str) -> ResearchPlan:
    return ResearchPlan(scope_notes="test", subtasks=[task(i) for i in ids])


@dataclass
class Seeder:
    """Adds sources/passages to an InMemoryEvidenceStore and records task results per round."""

    evidence: InMemoryEvidenceStore
    run_id: UUID
    _results: dict[tuple[str, int], list[UUID]] = field(default_factory=dict)
    _n: int = 0

    async def add(
        self,
        task_key: str,
        *texts: str,
        snippet: bool = False,
        round: int = 0,
        published: datetime | None = None,
    ) -> list[UUID]:
        self._n += 1
        url = f"https://example.test/doc/{self._n}"
        method = ExtractionMethod.SNIPPET if snippet else ExtractionMethod.HTML
        src, _ = await self.evidence.add_source(
            self.run_id,
            SourceIn(
                url=url,
                title=f"Source {self._n}",
                provider="fake",
                query="q",
                status=SourceStatus.SNIPPET_ONLY if snippet else SourceStatus.FETCHED,
                trust_reason="test",
                published_at=published,
                date_reason="test",
                retrieved_at=datetime.now(UTC),
                content_hash=text_hash(url),
                extraction_method=method,
            ),
        )
        ids = await self.evidence.add_passages(
            self.run_id,
            src.id,
            task_key,
            [
                PassageIn(locator=f"p{i}", text=t, passage_hash=text_hash(t))
                for i, t in enumerate(texts)
            ],
        )
        key = (task_key, round)
        self._results.setdefault(key, []).extend(ids)
        await self.evidence.save_task_result(
            self.run_id,
            TaskResearchResult(
                task_key=task_key, round=round, status="DONE", evidence_ids=self._results[key]
            ),
        )
        return ids


@dataclass
class Env:
    state: Any
    llm: FakeProvider
    store: InMemoryRunStore
    evidence: InMemoryEvidenceStore
    claims: InMemoryClaimStore
    seed: Seeder
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    llm_override: Any = None

    def deps(self) -> GraphDeps:
        return GraphDeps(
            llm=self.llm_override or self.llm,
            store=self.store,
            evidence=self.evidence,
            claims=self.claims,
            analysis=self.analysis,
        )


def make_env(make_state: Any, *task_ids: str, **overrides: Any) -> Env:
    p = plan(*(task_ids or ("t1",)))
    store = overrides.pop("store", None) or InMemoryRunStore()
    state = make_state(
        status=RunStatus.VERIFYING,
        plan=p,
        task_status={t.id: TaskStatus.DONE for t in p.subtasks},
        started_at=datetime.now(UTC),
        **overrides,
    )
    evidence = InMemoryEvidenceStore()
    return Env(
        state=state,
        llm=FakeProvider(),
        store=store,
        evidence=evidence,
        claims=InMemoryClaimStore(evidence=evidence),
        seed=Seeder(evidence, state.run_id),
    )


# ------------------------------------------------------------------ LLM payloads


def claim(
    text: str, *handles: str, quote: str | None = None, conditions: str = ""
) -> dict[str, Any]:
    return {
        "text": text,
        "evidence": list(handles),
        "quote": text if quote is None else quote,
        "conditions": conditions,
    }


def claims_out(*claims: dict[str, Any], followups: list[str] | None = None) -> dict[str, Any]:
    return {"claims": list(claims), "followup_queries": followups or []}


def link(handle: str, relation: str, quote: str, condition: str = "") -> dict[str, Any]:
    return {"evidence": handle, "relation": relation, "quote": quote, "condition": condition}


def judgement(handle: str, verdict: str, *links: dict[str, Any]) -> dict[str, Any]:
    return {"claim": handle, "verdict": verdict, "links": list(links), "explanation": "ok"}


def verifier_out(*judgements: dict[str, Any]) -> dict[str, Any]:
    return {"judgements": list(judgements)}


class SlowLLM:
    """Wraps a FakeProvider, sleeps per call and records the peak number of calls in flight."""

    def __init__(self, inner: FakeProvider, delay: float = 0.01) -> None:
        self.inner, self.delay = inner, delay
        self.provider, self.model = inner.provider, inner.model
        self.in_flight = 0
        self.peak = 0

    async def generate_structured[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output_type: type[T],
        purpose: str,
        max_tokens: int | None = None,
    ) -> LLMResult[T]:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            return await self.inner.generate_structured(
                system=system,
                prompt=prompt,
                output_type=output_type,
                purpose=purpose,
                max_tokens=max_tokens,
            )
        finally:
            self.in_flight -= 1
