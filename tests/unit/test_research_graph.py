"""Full graph with research deps: planner (FakeProvider) → researcher → verifier stub → writer stub.
Covers FR-02 → research wiring, OR-02 checkpointing of the researcher node."""

from app.config import Settings
from app.graph.builder import GraphDeps, ResearchDeps, run_graph
from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.store import InMemoryRunStore
from app.llm.fake import FakeProvider
from app.schemas.common import RunStatus, TaskStatus
from app.tools.fake import FakeFetcher, FakeSearch
from tests.unit._research_fakes import paragraph_extractor


def _research(evidence: InMemoryEvidenceStore) -> ResearchDeps:
    return ResearchDeps.from_settings(
        Settings(search_max_results=4, research_sources_per_task=2),
        search=FakeSearch(),
        fetcher=FakeFetcher(),
        extractor=paragraph_extractor,
        evidence=evidence,
    )


def test_research_deps_from_settings() -> None:
    deps = _research(InMemoryEvidenceStore())
    assert deps.search_max_results == 4
    assert deps.sources_per_task == 2
    assert deps.passages_per_source == Settings().research_passages_per_source


async def test_t02_full_graph_with_research_collects_evidence(make_state) -> None:
    llm, store, evidence = FakeProvider(), InMemoryRunStore(), InMemoryEvidenceStore()
    state = make_state()
    final = await run_graph(GraphDeps(llm=llm, store=store, research=_research(evidence)), state)

    assert final.plan is not None
    assert final.evidence_ids and final.source_ids
    assert set(final.evidence_ids) == set(evidence.evidence)
    assert set(final.task_status.values()) == {TaskStatus.DONE}
    assert final.usage.tool_calls > 0 and final.usage.llm_calls == 1
    # Verifier/writer are still stubs (Sprint 3), so the run ends PARTIAL, never COMPLETED.
    assert final.status == RunStatus.PARTIAL
    assert final.partial_reason == "verification and writing not implemented yet"
    nodes = [node for _, node, _, _ in store.checkpoints]
    assert nodes == ["planner", "researcher", "verifier", "writer"]
    researcher_state = store.checkpoints[1][2]
    assert researcher_state.status == RunStatus.VERIFYING
    assert researcher_state.evidence_ids == final.evidence_ids
    types = store.event_types(state.run_id)
    assert types.count("task_completed") == 3
    # No passage text is copied into events.
    for _, _, payload in store.events:
        assert "passage" not in payload


async def test_or02_resume_after_researcher_does_not_research_again(make_state) -> None:
    llm, store, evidence = FakeProvider(), InMemoryRunStore(), InMemoryEvidenceStore()
    await run_graph(GraphDeps(llm=llm, store=store, research=_research(evidence)), make_state())
    after_research = store.checkpoints[1][2]
    research = _research(evidence)
    resumed = await run_graph(
        GraphDeps(llm=FakeProvider(), store=InMemoryRunStore(), research=research),
        after_research,
    )
    assert research.search.calls == []  # type: ignore[attr-defined]
    assert resumed.evidence_ids == after_research.evidence_ids


async def test_crash_mid_research_resume_reuses_saved_tasks(make_state) -> None:
    llm, store, evidence = FakeProvider(), InMemoryRunStore(), InMemoryEvidenceStore()
    first = await run_graph(
        GraphDeps(llm=llm, store=store, research=_research(evidence)), make_state()
    )
    planner_state = store.checkpoints[0][2]
    # Pretend the worker died after the tasks were saved but before the researcher committed.
    research = _research(evidence)
    resumed = await run_graph(
        GraphDeps(llm=FakeProvider(), store=InMemoryRunStore(), research=research),
        planner_state,
    )
    assert research.search.calls == []  # type: ignore[attr-defined]
    assert resumed.evidence_ids == first.evidence_ids
    assert resumed.usage.tool_calls == first.usage.tool_calls
