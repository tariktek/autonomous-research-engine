"""Postgres implementation of RunStorePort. Every write is fenced by lease ownership."""

from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Checkpoint, Run, Task
from app.db.repository import append_event
from app.graph.store import ControlSignal, EventSpec, LeaseLost
from app.schemas.common import TaskStatus
from app.schemas.state import RunState


class PgRunStore:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], worker_id: str) -> None:
        self._sm = sessionmaker
        self._worker_id = worker_id

    async def check_control(self, run_id: UUID) -> ControlSignal:
        async with self._sm() as s:
            row = (
                await s.execute(
                    select(Run.cancel_requested).where(
                        Run.id == run_id, Run.lease_owner == self._worker_id
                    )
                )
            ).scalar_one_or_none()
        if row is None:
            raise LeaseLost(str(run_id))
        return ControlSignal(cancel_requested=row)

    async def emit(self, run_id: UUID, event_type: str, payload: dict[str, Any]) -> None:
        async with self._sm.begin() as s:
            await append_event(s, run_id, event_type, payload)

    async def commit_node(
        self, run_id: UUID, node: str, state: RunState, events: list[EventSpec]
    ) -> int:
        terminal = state.status.is_terminal
        values: dict[str, Any] = {
            "status": state.status.value,
            "usage_json": state.usage.model_dump(mode="json"),
            "errors_json": [e.model_dump(mode="json") for e in state.errors],
            "partial_reason": state.partial_reason,
            "state_version": Run.state_version + 1,
        }
        if terminal:
            values |= {"lease_owner": None, "lease_until": None}

        async with self._sm.begin() as s:
            version = (
                await s.execute(
                    update(Run)
                    .where(Run.id == run_id, Run.lease_owner == self._worker_id)
                    .values(**values)
                    .returning(Run.state_version)
                )
            ).scalar_one_or_none()
            if version is None:
                raise LeaseLost(str(run_id))
            s.add(
                Checkpoint(
                    run_id=run_id,
                    node=node,
                    state_json=state.model_dump(mode="json"),
                    version=version,
                )
            )
            await _sync_tasks(s, state)
            for event_type, payload in events:
                await append_event(s, run_id, event_type, payload)
        return version


async def _sync_tasks(s: AsyncSession, state: RunState) -> None:
    if state.plan is None:
        return
    rows = [
        {
            "run_id": state.run_id,
            "task_key": t.id,
            "question": t.question,
            "status": state.task_status.get(t.id, TaskStatus.PENDING).value,
            "depends_on": list(t.depends_on),
        }
        for t in state.plan.subtasks
    ]
    stmt = insert(Task).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[Task.run_id, Task.task_key], set_={"status": stmt.excluded.status}
    )
    await s.execute(stmt)
