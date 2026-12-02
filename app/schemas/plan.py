"""Planner contracts (FR-02).

`PlannerOutput` is the loose shape the LLM is asked to produce; `ResearchPlan` is the validated
domain object the rest of the system uses. Keeping them apart lets the structured-output schema
stay simple while domain rules (task cap, unique ids, acyclic deps) are enforced in code.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PlannerSubTask(BaseModel):
    id: str = Field(description="Short id such as t1, t2")
    question: str = Field(description="A focused sub-question that can be researched on its own")
    search_queries: list[str] = Field(description="1-3 web search queries for this sub-question")
    depends_on: list[str] = Field(description="Ids of sub-tasks whose answers this one needs")
    done_criteria: str = Field(description="What evidence would count as a complete answer")
    expected_output: str = Field(description="Shape of the answer, e.g. table row, number, list")


class PlannerOutput(BaseModel):
    scope_notes: str = Field(description="How the topic was interpreted and what is out of scope")
    subtasks: list[PlannerSubTask]


class SubTask(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(pattern=r"^t[0-9]{1,2}$")
    question: str = Field(min_length=5, max_length=500)
    search_queries: list[str] = Field(min_length=1, max_length=3)
    depends_on: list[str] = Field(default_factory=list)
    done_criteria: str = Field(min_length=3, max_length=500)
    expected_output: str = Field(min_length=1, max_length=300)


class ResearchPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_notes: str
    subtasks: list[SubTask] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def _check_graph(self) -> "ResearchPlan":
        ids = [t.id for t in self.subtasks]
        if len(ids) != len(set(ids)):
            raise ValueError("subtask ids must be unique")
        known = set(ids)
        for t in self.subtasks:
            missing = set(t.depends_on) - known
            if missing:
                raise ValueError(f"subtask {t.id} depends on unknown ids {sorted(missing)}")
            if t.id in t.depends_on:
                raise ValueError(f"subtask {t.id} depends on itself")
        _assert_acyclic({t.id: list(t.depends_on) for t in self.subtasks})
        return self

    @classmethod
    def from_planner_output(cls, out: PlannerOutput, max_tasks: int) -> "ResearchPlan":
        if len(out.subtasks) > max_tasks:
            raise ValueError(f"plan has {len(out.subtasks)} subtasks; the limit is {max_tasks}")
        return cls.model_validate(out.model_dump())


def _assert_acyclic(edges: dict[str, list[str]]) -> None:
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(node: str) -> None:
        if node in done:
            return
        if node in visiting:
            raise ValueError(f"dependency cycle involving {node}")
        visiting.add(node)
        for dep in edges.get(node, []):
            visit(dep)
        visiting.remove(node)
        done.add(node)

    for n in edges:
        visit(n)
