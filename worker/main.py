"""Research worker: claims runs from PostgreSQL, keeps the lease alive and executes the graph.

Crash recovery (NFR-02): if a worker dies its lease expires and another worker claims the run,
loads the latest checkpoint and continues from the last committed node.
"""

import asyncio
import contextlib
import logging
import os
import signal
import socket
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.researcher import ResearchDeps
from app.config import Settings, get_settings
from app.db import repository as repo
from app.db.models import Run
from app.db.session import make_engine, make_sessionmaker
from app.graph.builder import AnalysisConfig, GraphDeps, run_graph
from app.graph.evidence_store import EvidenceStorePort
from app.graph.store import LeaseLost, RunStorePort
from app.llm.base import LLMAdapter
from app.llm.factory import build_llm
from app.logging import configure_logging
from app.schemas.common import RunStatus
from app.schemas.runs import RunLimits
from app.schemas.state import RunState
from app.services.claim_store import PgClaimStore
from app.services.evidence_store import PgEvidenceStore
from app.services.run_store import PgRunStore
from app.tools.factory import build_extractor, build_fetcher, build_search
from app.tools.ports import Extractor, Fetcher, SearchAdapter

log = logging.getLogger("worker")

StoreFactory = Callable[[async_sessionmaker[AsyncSession], str], RunStorePort]
EvidenceFactory = Callable[[async_sessionmaker[AsyncSession], str], EvidenceStorePort]
ClaimFactory = Callable[[async_sessionmaker[AsyncSession], str], PgClaimStore]


@dataclass(frozen=True)
class ResearchTools:
    """Search + fetch + extract for the Researcher. None on the Worker keeps the stub."""

    search: SearchAdapter
    fetcher: Fetcher
    extractor: Extractor

    @classmethod
    def from_settings(cls, settings: Settings) -> "ResearchTools":
        return cls(
            search=build_search(settings),
            fetcher=build_fetcher(settings),
            extractor=build_extractor(settings),
        )


@dataclass
class Worker:
    sessionmaker: async_sessionmaker[AsyncSession]
    llm: LLMAdapter
    settings: Settings
    worker_id: str
    store_factory: StoreFactory = field(default=PgRunStore)
    tools: ResearchTools | None = None
    evidence_factory: EvidenceFactory = field(default=PgEvidenceStore)
    claim_factory: ClaimFactory = field(default=PgClaimStore)

    async def run_forever(self, stop: asyncio.Event) -> None:
        log.info("worker started", extra={"worker_id": self.worker_id})
        while not stop.is_set():
            handled = await self.run_once()
            if not handled:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), self.settings.worker_poll_seconds)
        log.info("worker stopped", extra={"worker_id": self.worker_id})

    async def run_once(self) -> bool:
        """Claim and execute at most one run. Returns True if a run was claimed."""
        async with self.sessionmaker.begin() as s:
            await repo.fail_exhausted_runs(s, self.settings.worker_max_claims)
            run = await repo.claim_next_run(
                s,
                self.worker_id,
                self.settings.worker_lease_seconds,
                self.settings.worker_max_claims,
            )
        if run is None:
            return False
        await self.execute(run)
        return True

    async def execute(self, run: Run) -> None:
        extra = {"run_id": run.id, "worker_id": self.worker_id}
        log.info("run claimed", extra=extra | {"status": run.status})
        renewer = asyncio.create_task(self._renew_lease(run.id))
        store = self.store_factory(self.sessionmaker, self.worker_id)
        try:
            state = await self._load_state(run)
            if run.status == RunStatus.QUEUED:
                await store.commit_node(
                    run.id,
                    "start",
                    state,
                    [
                        ("run_started", {"worker_id": self.worker_id}),
                        ("status_changed", {"from": run.status, "to": state.status.value}),
                    ],
                )
            else:
                await store.emit(run.id, "run_resumed", {"status": state.status.value})
            deps = self._graph_deps(store)
            final = await run_graph(deps, state)
            log.info("run finished", extra=extra | {"status": final.status.value})
        except LeaseLost:
            log.warning("lease lost; abandoning run", extra=extra)
        except Exception:
            # Unexpected bug: release the lease so the run is retried; after
            # WORKER_MAX_CLAIMS attempts it is marked FAILED.
            log.exception("run crashed", extra=extra)
            await self._release(run.id)
        finally:
            renewer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renewer

    def _graph_deps(self, store: RunStorePort) -> GraphDeps:
        """Full pipeline when research tools are configured; without tools the Sprint 1 stubs
        run (kept for focused worker tests)."""
        if self.tools is None:
            return GraphDeps(
                llm=self.llm, store=store, validation_retries=self.settings.llm_validation_retries
            )
        evidence = self.evidence_factory(self.sessionmaker, self.worker_id)
        claims = self.claim_factory(self.sessionmaker, self.worker_id)
        return GraphDeps(
            llm=self.llm,
            store=store,
            validation_retries=self.settings.llm_validation_retries,
            research=ResearchDeps.from_settings(
                self.settings,
                search=self.tools.search,
                fetcher=self.tools.fetcher,
                extractor=self.tools.extractor,
                evidence=evidence,
            ),
            evidence=evidence,
            claims=claims,
            reports=claims,
            analysis=AnalysisConfig.from_settings(self.settings),
        )

    async def _load_state(self, run: Run) -> RunState:
        async with self.sessionmaker() as s:
            cp = await repo.latest_checkpoint(s, run.id)
        if cp is not None:
            return RunState.model_validate(cp.state_json)
        return RunState(
            run_id=run.id,
            owner_id=run.owner_id,
            topic=run.topic,
            language=run.language,
            scope=run.scope,
            source_preferences=list(run.source_preferences),
            limits=RunLimits.model_validate(run.limits_json),
            status=RunStatus.PLANNING,
        )

    async def _renew_lease(self, run_id: uuid.UUID) -> None:
        interval = max(self.settings.worker_lease_seconds / 3, 0.5)
        while True:
            await asyncio.sleep(interval)
            async with self.sessionmaker.begin() as s:
                ok = await repo.renew_lease(
                    s, run_id, self.worker_id, self.settings.worker_lease_seconds
                )
            if not ok:
                return

    async def _release(self, run_id: uuid.UUID) -> None:
        async with self.sessionmaker.begin() as s:
            await repo.release_lease(s, run_id, self.worker_id)


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = make_engine(settings.database_url)
    worker = Worker(
        sessionmaker=make_sessionmaker(engine),
        llm=build_llm(settings),
        settings=settings,
        tools=ResearchTools.from_settings(settings),
        worker_id=f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}",
    )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows
            loop.add_signal_handler(sig, stop.set)
    try:
        await worker.run_forever(stop)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
