"""Verifier node (EV-04, OR-04, UI-05, OR-01/02): budget stop, re-research decision, rounds,
cancel, lease loss, bounded concurrency, resume, and the full fake-provider pipeline."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.config import Settings
from app.graph.builder import GraphDeps, ResearchDeps, run_graph
from app.graph.claim_store import InMemoryClaimStore
from app.graph.deps import AnalysisConfig
from app.graph.evidence_store import InMemoryEvidenceStore
from app.graph.store import InMemoryRunStore, LeaseLost
from app.graph.verify_node import run_verifier
from app.llm.base import LLMPermanentError
from app.llm.fake import FakeProvider
from app.schemas.claims import ClaimIn, Verdict
from app.schemas.common import RunStatus, TaskStatus, Usage
from app.tools.extract import extract_document
from app.tools.fake import FakeFetcher, FakeSearch
from tests.unit._research_fakes import LoggingRunStore
from tests.unit._verify_fakes import (
    SlowLLM,
    claim,
    claims_out,
    judgement,
    link,
    make_env,
    verifier_out,
)

P1 = "In mode A the chip draws 42 mA at 240 MHz on the reference board."
P2 = "The board idles at 3.3 V and draws 12 mA with radios disabled."
Q1 = "draws 42 mA at 240 MHz"
Q2 = "draws 12 mA with radios disabled"


def _supported(handle: str = "C1", quote: str = Q1) -> dict[str, Any]:
    return verifier_out(judgement(handle, "SUPPORTED", link("E1", "supports", quote)))


def _insufficient() -> dict[str, Any]:
    return verifier_out(judgement("C1", "INSUFFICIENT"))


# ------------------------------------------------------------------ budget (OR-04)


async def test_or04_budget_refused_before_verification_keeps_claims_unverified(make_state) -> None:
    env = make_env(make_state, "t1")
    await env.seed.add("t1", P1)
    env.analysis = AnalysisConfig(claims_max_output_tokens=200, verifier_max_output_tokens=60_000)
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1)))

    delta = await run_verifier(env.state, env.deps())

    assert env.llm.calls_for("verifier") == 0  # the reservation was refused: no call
    [stored] = env.claims.claims
    assert stored.verdict == Verdict.UNVERIFIED and stored.reason_code == "budget_exhausted"
    assert delta["status"] == RunStatus.WRITING
    assert delta["partial_reason"] == "token limit reached (40000)"
    assert delta["research_targets"] == {}
    assert delta["usage"].llm_calls == 1 and delta["usage"].input_tokens > 0
    assert "analysis_stopped" in env.store.event_types(env.state.run_id)


async def test_or04_budget_stop_is_sticky_across_tasks(make_state) -> None:
    env = make_env(make_state, "t1", "t2", limits=_limits(max_parallel=1))
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)
    env.analysis = AnalysisConfig(claims_max_output_tokens=200, verifier_max_output_tokens=60_000)
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1)))
    delta = await run_verifier(env.state, env.deps())
    assert env.llm.calls_for("claims") == 1  # t2 never called the model after the stop
    assert delta["status"] == RunStatus.WRITING and delta["partial_reason"]


def _limits(**kw: Any) -> Any:
    from app.schemas.runs import RunLimits

    return RunLimits(**kw)


# ------------------------------------------------------------ re-research decision


async def test_ev04_gap_with_rounds_left_schedules_research(make_state) -> None:
    env = make_env(make_state, "t1", "t2", "t3", limits=_limits(max_parallel=1))
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)
    # t3 has no evidence at all: a gap without any LLM call.
    env.llm.queue(
        "claims",
        claims_out(claim("Draws 42 mA", "E1", quote=Q1), followups=["chip current mode B"]),
        claims_out(claim("Idles at 12 mA", "E1", quote=Q2)),
    )
    env.llm.queue("verifier", _insufficient(), _supported(quote=Q2))

    delta = await run_verifier(env.state, env.deps())

    assert delta["status"] == RunStatus.RESEARCHING
    assert delta["round"] == 1
    plan = env.state.plan
    assert delta["research_targets"] == {
        "t1": ["chip current mode B"],
        "t3": [plan.subtasks[2].question],
    }
    events = [(t, p) for _, t, p in env.store.events]
    assert ("research_round_scheduled", {"round": 1, "tasks": ["t1", "t3"]}) in events
    counts = [p for t, p in events if t == "claims_verified"]
    assert counts == [
        {"task_id": "t1", "supported": 0, "contradicted": 0, "insufficient": 1, "unverified": 0},
        {"task_id": "t2", "supported": 1, "contradicted": 0, "insufficient": 0, "unverified": 0},
    ]
    # claim_ids in plan order, appended to the committed ones.
    assert delta["claim_ids"] == [c.id for c in env.claims.claims]
    assert "partial_reason" not in delta


@pytest.mark.parametrize("exhausted", ["rounds", "tool_calls", "time", "tokens"])
async def test_ev04_gap_without_resources_goes_to_writing(make_state, exhausted: str) -> None:
    overrides: dict[str, Any] = {}
    store = LoggingRunStore()
    now = [datetime.now(UTC)]
    if exhausted == "rounds":
        overrides = {"round": 2, "research_targets": {"t1": ["q"]}}
    elif exhausted == "tool_calls":
        overrides = {"usage": Usage(tool_calls=30)}
    elif exhausted == "tokens":
        overrides = {"usage": Usage(input_tokens=34_500)}
    elif exhausted == "time":
        # Time runs out while the task is analysed, after its last LLM call.
        def jump(_run: Any, event: str, _payload: Any) -> None:
            if event == "claims_verified":
                now[0] += timedelta(hours=1)

        store.on_emit = jump
    env = make_env(make_state, "t1", store=store, **overrides)
    await env.seed.add("t1", P1)
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1), followups=["more"]))
    env.llm.queue("verifier", _insufficient())

    delta = await run_verifier(env.state, env.deps(), clock=lambda: now[0])

    assert env.llm.calls_for("verifier") == 1
    assert delta["status"] == RunStatus.WRITING
    assert delta["research_targets"] == {}
    assert "round" not in delta and "partial_reason" not in delta


async def test_ev04_no_gap_goes_to_writing(make_state) -> None:
    env = make_env(make_state, "t1")
    await env.seed.add("t1", P1)
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1)))
    env.llm.queue("verifier", _supported())
    delta = await run_verifier(env.state, env.deps())
    assert delta["status"] == RunStatus.WRITING and delta["research_targets"] == {}


async def test_ev04_round_gt0_supersedes_only_targets(make_state) -> None:
    env = make_env(make_state, "t1", "t2", round=1, research_targets={"t1": ["chip current"]})
    run_id = env.state.run_id
    [old_t1] = await env.claims.add_claims(run_id, [_old("t1")])
    [old_t2] = await env.claims.add_claims(run_id, [_old("t2")])
    await env.seed.add("t1", P1, round=0)
    [new_ev] = await env.seed.add("t1", P2, round=1)
    await env.seed.add("t2", P2, round=0)
    env.state = env.state.model_copy(update={"claim_ids": [old_t1.id, old_t2.id]})
    env.llm.queue("claims", claims_out(claim("Idles at 12 mA", "E1", quote=Q2)))
    env.llm.queue("verifier", _supported(quote=Q2))

    delta = await run_verifier(env.state, env.deps())

    assert env.llm.calls_for("claims") == 1  # t2 is not re-verified
    # Newest round first: the round-1 passage is E1.
    assert "draws 12 mA" in env.llm.calls[0]["prompt"].split("id=E2")[0]
    current = await env.claims.list_claims(run_id)
    assert {c.id for c in current} == {old_t2.id, delta["claim_ids"][-1]}
    new = next(c for c in current if c.task_key == "t1")
    assert new.round == 1 and new.links[0].evidence_id == new_ev
    everything = await env.claims.list_claims(run_id, include_superseded=True)
    assert next(c for c in everything if c.id == old_t1.id).superseded
    assert delta["claim_ids"][:2] == [old_t1.id, old_t2.id]
    assert delta["status"] == RunStatus.WRITING


async def test_l1_round_stopped_before_verifying_keeps_earlier_claims(make_state) -> None:
    """A follow-up round whose verifier call fails stores only UNVERIFIED claims; the earlier
    round's claims of that task stay current (partial results keep collected work)."""
    env = make_env(make_state, "t1", round=1, research_targets={"t1": ["chip current"]})
    run_id = env.state.run_id
    [old_t1] = await env.claims.add_claims(run_id, [_old("t1")])
    await env.seed.add("t1", P1, round=0)
    await env.seed.add("t1", P2, round=1)
    env.llm.queue("claims", claims_out(claim("Idles at 12 mA", "E1", quote=Q2)))
    env.llm.queue("verifier", LLMPermanentError("bad_request", "x"))

    await run_verifier(env.state, env.deps())

    current = await env.claims.list_claims(run_id)
    assert old_t1.id in {c.id for c in current}
    assert {c.verdict for c in current if c.round == 1} == {Verdict.UNVERIFIED}


def _old(task_key: str) -> ClaimIn:
    return ClaimIn(task_key=task_key, round=0, text="old claim", verdict=Verdict.INSUFFICIENT)


# ------------------------------------------------------------ cancel / lease (UI-05)


async def test_ui05_cancel_before_start_makes_no_llm_call(make_state) -> None:
    env = make_env(make_state, "t1")
    await env.seed.add("t1", P1)
    env.store.cancel.add(env.state.run_id)
    delta = await run_verifier(env.state, env.deps())
    assert env.llm.calls == []
    assert delta["status"] == RunStatus.CANCELLED


async def test_ui05_cancel_mid_node_keeps_finished_claims(make_state) -> None:
    store = LoggingRunStore()
    env = make_env(make_state, "t1", "t2", limits=_limits(max_parallel=1), store=store)
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1)))
    env.llm.queue("verifier", _supported())

    def cancel(run_id: Any, event: str, _payload: Any) -> None:
        if event == "claims_verified":
            store.cancel.add(run_id)

    store.on_emit = cancel
    delta = await run_verifier(env.state, env.deps())
    assert delta["status"] == RunStatus.CANCELLED
    assert env.llm.calls_for("claims") == 1
    assert len(delta["claim_ids"]) == 1 and env.claims.claims[0].task_key == "t1"


async def test_lease_lost_propagates(make_state) -> None:
    env = make_env(make_state, "t1", "t2")
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)
    env.store.lost.add(env.state.run_id)
    with pytest.raises(LeaseLost):
        await run_verifier(env.state, env.deps())


async def test_lease_lost_while_storing_claims_propagates(make_state) -> None:
    env = make_env(make_state, "t1", "t2")
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)
    env.claims.lost.add(env.state.run_id)
    with pytest.raises(LeaseLost):
        await run_verifier(env.state, env.deps())


# --------------------------------------------------- isolation / concurrency (OR-01)


async def test_or01_one_task_failure_does_not_stop_others(make_state) -> None:
    env = make_env(make_state, "t1", "t2", limits=_limits(max_parallel=1))
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)
    env.llm.queue("claims", LLMPermanentError("bad_request", "x"))  # t2 uses the fake default
    delta = await run_verifier(env.state, env.deps())
    assert [e.code for e in delta["errors"]] == ["bad_request"]
    assert {c.task_key for c in env.claims.claims} == {"t2"}
    assert all(c.verdict == Verdict.SUPPORTED for c in env.claims.claims)


async def test_or01_crashing_task_is_isolated(make_state) -> None:
    env = make_env(make_state, "t1", "t2")
    await env.seed.add("t1", P1)
    await env.seed.add("t2", P2)

    class Flaky(InMemoryClaimStore):
        async def add_claims(self, run_id: Any, claims: list[ClaimIn], **kw: Any) -> Any:
            if claims and claims[0].task_key == "t1":
                raise RuntimeError("boom with page text " + P1)
            return await super().add_claims(run_id, claims, **kw)

    env.claims = Flaky(evidence=env.evidence)
    delta = await run_verifier(env.state, env.deps())
    [err] = delta["errors"]
    assert err.code == "internal_error" and "42 mA" not in err.message
    assert {c.task_key for c in env.claims.claims} == {"t2"}
    # A crashed task is not a research gap; t2 is supported → straight to writing.
    assert delta["status"] == RunStatus.WRITING


async def test_or01_parallelism_bounded_by_max_parallel(make_state) -> None:
    ids = ("t1", "t2", "t3", "t4", "t5")
    env = make_env(make_state, *ids, limits=_limits(max_parallel=2))
    for t in ids:
        await env.seed.add(t, P1)
    slow = SlowLLM(env.llm)
    env.llm_override = slow
    delta = await run_verifier(env.state, env.deps())
    assert slow.peak == 2
    assert env.llm.calls_for("claims") == 5 and env.llm.calls_for("verifier") == 5
    # Merge order is plan order regardless of completion order.
    task_of = {c.id: c.task_key for c in env.claims.claims}
    assert [task_of[i] for i in delta["claim_ids"]] == list(ids)
    assert delta["usage"].llm_calls == 10


# ----------------------------------------------------------------- resume (OR-02)


async def test_or02_resume_reuses_claims_of_this_round(make_state) -> None:
    env = make_env(make_state, "t1")
    await env.seed.add("t1", P1)
    first = await run_verifier(env.state, env.deps())
    calls = len(env.llm.calls)
    again = await run_verifier(env.state, env.deps())  # crash before commit → node re-runs
    assert len(env.llm.calls) == calls
    assert again["claim_ids"] == first["claim_ids"]
    assert again["status"] == first["status"] == RunStatus.WRITING


async def test_verifier_without_plan_writes_error(make_state) -> None:
    env = make_env(make_state, "t1")
    env.state = env.state.model_copy(update={"plan": None})
    delta = await run_verifier(env.state, env.deps())
    assert delta["status"] == RunStatus.WRITING
    assert delta["errors"][-1].code == "no_plan"


# --------------------------------------------- fake defaults: offline full pipeline


async def test_ev04_full_fake_pipeline_reaches_writing_with_supported_claims(make_state) -> None:
    llm, store = FakeProvider(), InMemoryRunStore()
    evidence = InMemoryEvidenceStore()
    claims = InMemoryClaimStore(evidence=evidence)
    research = ResearchDeps.from_settings(
        Settings(),
        search=FakeSearch(),
        fetcher=FakeFetcher(),
        extractor=extract_document,
        evidence=evidence,
    )
    deps = GraphDeps(llm=llm, store=store, research=research, evidence=evidence, claims=claims)
    state = make_state()

    final = await run_graph(deps, state)

    nodes = [node for _, node, _, _ in store.checkpoints]
    assert nodes == ["planner", "researcher", "verifier", "writer"]
    after_verify = store.checkpoints[2][2]
    assert after_verify.status == RunStatus.WRITING
    assert after_verify.claim_ids and after_verify.claim_ids == final.claim_ids
    stored = await claims.list_claims(state.run_id)
    assert stored and all(c.verdict == Verdict.SUPPORTED for c in stored)
    assert {c.task_key for c in stored} == {"t1", "t2", "t3"}
    for c in stored:
        assert c.links and all(ln.evidence_id in evidence.evidence for ln in c.links)
    assert llm.calls_for("claims") == 3 and llm.calls_for("verifier") == 3
    assert after_verify.usage.llm_calls == 7  # planner + 3 x (claims + verifier)
    assert set(after_verify.task_status.values()) == {TaskStatus.DONE}
    # Event payloads carry counts only, never passage or claim text.
    for _, kind, payload in store.events:
        if kind == "claims_verified":
            assert set(payload) == {
                "task_id",
                "supported",
                "contradicted",
                "insufficient",
                "unverified",
            }


async def test_or04_time_limit_mid_node_stops_llm_calls(make_state) -> None:
    store = LoggingRunStore()
    env = make_env(make_state, "t1", store=store)
    await env.seed.add("t1", P1)
    now = [datetime.now(UTC)]

    def jump(_run: Any, event: str, _payload: Any) -> None:
        if event == "verification_started":
            now[0] += timedelta(hours=1)  # passes during claim extraction

    store.on_emit = jump
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1)))
    delta = await run_verifier(env.state, env.deps(), clock=lambda: now[0])
    assert env.llm.calls == []  # the extraction call itself was refused
    assert delta["status"] == RunStatus.WRITING
    assert delta["partial_reason"] == "time limit reached (300s)"
    assert [e.code for e in delta["errors"]] == ["time_limit"]


async def test_or04_time_limit_between_extraction_and_verification(make_state) -> None:
    env = make_env(make_state, "t1")
    await env.seed.add("t1", P1)
    now = [datetime.now(UTC)]
    real = env.llm.generate_structured

    async def tick(**kw: Any) -> Any:
        result = await real(**kw)
        now[0] += timedelta(hours=1)
        return result

    env.llm.generate_structured = tick  # type: ignore[method-assign]
    env.llm.queue("claims", claims_out(claim("Draws 42 mA", "E1", quote=Q1)))
    delta = await run_verifier(env.state, env.deps(), clock=lambda: now[0])
    [stored] = env.claims.claims
    assert stored.verdict == Verdict.UNVERIFIED and stored.reason_code == "time_limit"
    assert delta["status"] == RunStatus.WRITING and delta["partial_reason"]


@pytest.mark.parametrize(
    "bad",
    [
        claim("No citation", quote=Q1),
        claim("x", "E1", quote=Q1),
        claim("Empty quote", "E1", quote="   "),
    ],
)
async def test_ev04_invalid_claim_shapes_are_retried(make_state, bad: dict[str, Any]) -> None:
    env = make_env(make_state, "t1")
    await env.seed.add("t1", P1)
    env.llm.queue("claims", claims_out(bad))  # then the fake default answers correctly
    await run_verifier(env.state, env.deps())
    assert env.llm.calls_for("claims") == 2
    assert "rejected by validation" in env.llm.calls[1]["prompt"]
    assert [c.verdict for c in env.claims.claims] == [Verdict.SUPPORTED]
