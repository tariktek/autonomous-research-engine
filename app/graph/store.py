"""Persistence port used by the graph. The Postgres implementation lives in
app/services/run_store.py; tests use the in-memory one below."""

from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

from app.schemas.state import RunState

EventSpec = tuple[str, dict[str, Any]]


class LeaseLost(Exception):
    """This worker no longer owns the run; it must stop without writing anything."""


@dataclass(frozen=True)
class ControlSignal:
    cancel_requested: bool


class RunStorePort(Protocol):
    async def check_control(self, run_id: UUID) -> ControlSignal:
        """Return control flags; raise LeaseLost if this worker lost the run."""
        ...

    async def emit(self, run_id: UUID, event_type: str, payload: dict[str, Any]) -> None: ...

    async def commit_node(
        self, run_id: UUID, node: str, state: RunState, events: list[EventSpec]
    ) -> int:
        """Atomically persist state (status, usage, tasks), a checkpoint and events.

        Returns the new state version; raises LeaseLost if the lease is gone (OR-02)."""
        ...


@dataclass
class InMemoryRunStore:
    """Test double with the same semantics as the Postgres store."""

    cancel: set[UUID] = field(default_factory=set)
    lost: set[UUID] = field(default_factory=set)
    checkpoints: list[tuple[UUID, str, RunState, int]] = field(default_factory=list)
    events: list[tuple[UUID, str, dict[str, Any]]] = field(default_factory=list)
    versions: dict[UUID, int] = field(default_factory=dict)

    async def check_control(self, run_id: UUID) -> ControlSignal:
        if run_id in self.lost:
            raise LeaseLost(str(run_id))
        return ControlSignal(cancel_requested=run_id in self.cancel)

    async def emit(self, run_id: UUID, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((run_id, event_type, payload))

    async def commit_node(
        self, run_id: UUID, node: str, state: RunState, events: list[EventSpec]
    ) -> int:
        if run_id in self.lost:
            raise LeaseLost(str(run_id))
        version = self.versions.get(run_id, 0) + 1
        self.versions[run_id] = version
        self.checkpoints.append((run_id, node, state, version))
        for event_type, payload in events:
            self.events.append((run_id, event_type, payload))
        return version

    def event_types(self, run_id: UUID) -> list[str]:
        return [t for r, t, _ in self.events if r == run_id]
