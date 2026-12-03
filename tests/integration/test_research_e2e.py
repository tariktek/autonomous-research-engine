"""Sprint 2 exit criterion: a run creates real source and passage rows (EV-01, EV-02, OR-01).

Real worker + Postgres stores + real extractor; search and fetch are the offline fakes.
"""

import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import Event, Evidence, Run, Source, Task, TaskResult
from app.llm.fake import FakeProvider
from app.schemas.common import RunStatus
from app.schemas.evidence import SourceStatus, TaskResearchResult
from app.schemas.runs import RunCreate
from app.services.run_service import RunService
from app.tools.extract import make_extractor
from app.tools.fake import FakeFetcher, FakeSearch
from app.tools.ports import ToolBlocked
from worker.main import ResearchTools, Worker

pytestmark = pytest.mark.db


async def _start(sm: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    return (await RunService(sm).create("alice", RunCreate(topic="ESP32-S3 edge AI"), None)).run_id


async def test_sprint2_run_persists_sources_and_evidence(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _start(sessionmaker)
    tools = ResearchTools(
        search=FakeSearch(), fetcher=FakeFetcher(), extractor=make_extractor(test_settings)
    )
    worker = Worker(
        sessionmaker=sessionmaker,
        llm=FakeProvider(),
        settings=test_settings,
        worker_id="w-e2e",
        tools=tools,
    )
    assert await worker.run_once()

    async with sessionmaker() as s:
        run = await s.get(Run, run_id)
        assert run is not None
        # With the default fake verifier and writer the whole pipeline finishes.
        assert run.status == RunStatus.COMPLETED
        n_sources = await s.scalar(select(func.count()).where(Source.run_id == run_id))
        n_evidence = await s.scalar(select(func.count()).where(Evidence.run_id == run_id))
        assert n_sources and n_sources > 0
        assert n_evidence and n_evidence > 0
        passages = list(
            (await s.execute(select(Evidence.passage).where(Evidence.run_id == run_id))).scalars()
        )
        # The extractor groups short paragraphs into ~1200-char passages, so relevance is judged
        # per passage, not per paragraph; every kept passage must mention the topic.
        assert all("ESP32-S3" in p for p in passages)
        tasks = list((await s.execute(select(Task).where(Task.run_id == run_id))).scalars())
        assert tasks and all(t.status == "DONE" for t in tasks)
        results = list(
            (
                await s.execute(
                    select(TaskResult.task_key, TaskResult.result_json).where(
                        TaskResult.run_id == run_id
                    )
                )
            ).all()
        )
        assert {k for k, _ in results} == {t.task_key for t in tasks}
        assert all(TaskResearchResult.model_validate(data).round == 0 for _, data in results)
        events = list(
            (
                await s.execute(
                    select(Event.event_type).where(Event.run_id == run_id).order_by(Event.seq)
                )
            ).scalars()
        )
    assert events.count("task_completed") == len(tasks)
    assert "run_finished" in events

    page = await RunService(sessionmaker).evidence("alice", run_id, None, 200)
    assert len(page.items) == n_evidence
    assert all(item.source.status == SourceStatus.FETCHED for item in page.items)


async def test_sec01_blocked_fetch_leaves_no_evidence(
    sessionmaker: async_sessionmaker[AsyncSession], test_settings: Settings
) -> None:
    run_id = await _start(sessionmaker)

    class BlockingFetcher(FakeFetcher):
        async def fetch(self, url: str, *, trace_id: uuid.UUID):  # type: ignore[no-untyped-def]
            raise ToolBlocked("ssrf_blocked", "test")

    tools = ResearchTools(
        search=FakeSearch(), fetcher=BlockingFetcher(), extractor=make_extractor(test_settings)
    )
    worker = Worker(
        sessionmaker=sessionmaker,
        llm=FakeProvider(),
        settings=test_settings,
        worker_id="w-block",
        tools=tools,
    )
    assert await worker.run_once()
    async with sessionmaker() as s:
        run = await s.get(Run, run_id)
        assert run is not None
        assert run.status == RunStatus.PARTIAL
        assert run.partial_reason == "research found no usable evidence"
        statuses = set(
            (await s.execute(select(Source.status).where(Source.run_id == run_id))).scalars()
        )
        assert statuses == {SourceStatus.BLOCKED}
        assert await s.scalar(select(func.count()).where(Evidence.run_id == run_id)) == 0
