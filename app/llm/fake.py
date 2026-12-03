"""Deterministic offline provider for tests, CI and the no-key demo mode.

Responses are chosen per `purpose`: a scripted queue first, then a built-in default generator.
Scripted entries may be a dict (validated into the requested type) or an exception to raise.
"""

import json
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMError, LLMOutputInvalid, LLMResult
from app.schemas.common import Usage

ScriptItem = dict[str, Any] | LLMError
DefaultFn = Callable[[str, str], dict[str, Any]]


def _default_plan(system: str, prompt: str) -> dict[str, Any]:
    topic = _extract_topic(prompt)
    return {
        "scope_notes": f"Fake plan for: {topic}",
        "subtasks": [
            {
                "id": "t1",
                "question": f"What are the key facts about {topic}?",
                "search_queries": [f"{topic} overview"],
                "depends_on": [],
                "done_criteria": "At least two independent sources",
                "expected_output": "Bullet list of facts",
            },
            {
                "id": "t2",
                "question": f"What measurements or numbers are reported for {topic}?",
                "search_queries": [f"{topic} benchmark", f"{topic} measurements"],
                "depends_on": [],
                "done_criteria": "Numbers with measurement conditions",
                "expected_output": "Table rows",
            },
            {
                "id": "t3",
                "question": f"What are the open questions or disagreements about {topic}?",
                "search_queries": [f"{topic} limitations"],
                "depends_on": ["t1", "t2"],
                "done_criteria": "Conflicts listed with their sources",
                "expected_output": "List of open questions",
            },
        ],
    }


def _extract_topic(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.lower().startswith("topic:"):
            return line.split(":", 1)[1].strip()[:200]
    return "the topic"


DEFAULTS: dict[str, DefaultFn] = {"planner": _default_plan}


def register_default(purpose: str, fn: DefaultFn) -> None:
    """Agents register a deterministic offline answer for their purpose (claims, verifier,
    writer ...) so the fake-provider demo runs end to end. The generator gets (system, prompt)
    and returns a dict for the requested output type."""
    DEFAULTS[purpose] = fn


class FakeProvider:
    provider = "fake"
    model = "fake-model"

    def __init__(self, script: dict[str, list[ScriptItem]] | None = None) -> None:
        self._script: dict[str, deque[ScriptItem]] = defaultdict(deque)
        for purpose, items in (script or {}).items():
            self._script[purpose].extend(items)
        self.calls: list[dict[str, str]] = []

    def queue(self, purpose: str, *items: ScriptItem) -> None:
        self._script[purpose].extend(items)

    def calls_for(self, purpose: str) -> int:
        return sum(1 for c in self.calls if c["purpose"] == purpose)

    async def generate_structured[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output_type: type[T],
        purpose: str,
        max_tokens: int | None = None,
    ) -> LLMResult[T]:
        self.calls.append({"purpose": purpose, "system": system, "prompt": prompt})
        usage = Usage(input_tokens=(len(system) + len(prompt)) // 4, output_tokens=200, llm_calls=1)

        if self._script[purpose]:
            item = self._script[purpose].popleft()
        elif purpose in DEFAULTS:
            item = DEFAULTS[purpose](system, prompt)
        else:
            raise LLMOutputInvalid("fake_no_script", f"no fake response for purpose={purpose}")

        if isinstance(item, LLMError):
            item.usage = usage
            raise item
        try:
            output = output_type.model_validate(item)
        except ValidationError as exc:
            raise LLMOutputInvalid("schema_mismatch", str(exc), usage=usage) from exc
        usage.output_tokens = len(json.dumps(item)) // 4
        return LLMResult(
            output=output, usage=usage, model=self.model, provider=self.provider, duration_ms=1
        )
