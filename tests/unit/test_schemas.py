import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas.plan import PlannerOutput, ResearchPlan
from app.schemas.runs import RunCreate, RunLimits


def _task(tid: str, deps: list[str] | None = None) -> dict[str, object]:
    return {
        "id": tid,
        "question": f"Question for {tid}?",
        "search_queries": ["q"],
        "depends_on": deps or [],
        "done_criteria": "two sources",
        "expected_output": "list",
    }


class TestRunCreate:
    def test_t01_fr01_blank_topic_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunCreate(topic="   ")

    def test_t01_fr01_unknown_field_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunCreate.model_validate({"topic": "Edge AI", "surprise": 1})

    def test_or04_default_limits_match_srs(self) -> None:
        limits = RunLimits()
        assert (limits.max_tasks, limits.max_parallel, limits.max_tool_calls) == (6, 3, 30)
        assert (limits.max_research_rounds, limits.max_seconds, limits.max_tokens) == (
            2,
            300,
            40_000,
        )
        assert str(limits.max_cost_usd) == "1.0"

    @pytest.mark.parametrize(
        "field,value", [("max_tasks", 7), ("max_cost_usd", "0"), ("max_seconds", 5)]
    )
    def test_or04_limits_out_of_range_rejected(self, field: str, value: object) -> None:
        with pytest.raises(ValidationError):
            RunLimits.model_validate({field: value})


class TestResearchPlan:
    def test_fr02_valid_plan(self) -> None:
        plan = ResearchPlan.model_validate(
            {"scope_notes": "s", "subtasks": [_task("t1"), _task("t2", ["t1"])]}
        )
        assert [t.id for t in plan.subtasks] == ["t1", "t2"]

    @pytest.mark.parametrize(
        "subtasks",
        [
            [_task("t1"), _task("t1")],
            [_task("t1", ["t9"])],
            [_task("t1", ["t1"])],
            [_task("t1", ["t2"]), _task("t2", ["t1"])],
            [],
        ],
        ids=["duplicate", "unknown-dep", "self-dep", "cycle", "empty"],
    )
    def test_fr02_invalid_plans_rejected(self, subtasks: list[dict[str, object]]) -> None:
        with pytest.raises(ValidationError):
            ResearchPlan.model_validate({"scope_notes": "s", "subtasks": subtasks})

    def test_fr02_plan_respects_run_task_limit(self) -> None:
        out = PlannerOutput.model_validate(
            {"scope_notes": "s", "subtasks": [_task(f"t{i}") for i in range(1, 5)]}
        )
        with pytest.raises(ValueError, match="limit is 3"):
            ResearchPlan.from_planner_output(out, max_tasks=3)


def test_api_keys_parsing() -> None:
    s = Settings(api_keys="a:alice, b:bob")  # type: ignore[arg-type]
    assert s.api_key_owners() == {"a": "alice", "b": "bob"}
    with pytest.raises(ValueError):
        Settings(api_keys="broken").api_key_owners()  # type: ignore[arg-type]
