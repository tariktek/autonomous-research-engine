"""AnthropicProvider behaviour against a stub client (no network, no key)."""

import os
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from app.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from app.llm.base import LLMOutputInvalid, LLMRefusal
from app.schemas.plan import PlannerOutput

PLAN = PlannerOutput(scope_notes="s", subtasks=[])


class StubMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    async def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _response(stop_reason: str = "end_turn", parsed: Any = PLAN, **extra: Any) -> Any:
    return SimpleNamespace(
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        stop_details=extra.get("stop_details"),
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=1_000, output_tokens=500, cache_read_input_tokens=0),
        _request_id="req_test",
    )


def _provider(response: Any, **kw: Any) -> tuple[AnthropicProvider, StubMessages]:
    messages = StubMessages(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    provider = AnthropicProvider(
        model="claude-opus-5-5",
        effort="medium",
        max_output_tokens=4000,
        client=client,  # type: ignore[arg-type]
        **kw,
    )
    return provider, messages


async def _call(provider: AnthropicProvider) -> Any:
    return await provider.generate_structured(
        system="sys", prompt="Topic: x", output_type=PlannerOutput, purpose="planner"
    )


async def test_success_reports_usage_and_cost() -> None:
    provider, messages = _provider(_response())
    result = await _call(provider)
    assert result.output == PLAN
    assert result.usage.input_tokens == 1_000 and result.usage.output_tokens == 500
    # $4/MTok in, $20/MTok out
    assert result.usage.cost_usd == Decimal("0.004") + Decimal("0.010")
    assert result.request_id == "req_test"
    assert messages.kwargs["output_format"] is PlannerOutput
    assert messages.kwargs["output_config"] == {"effort": "medium"}
    assert messages.kwargs["betas"] == [FALLBACK_BETA]
    assert messages.kwargs["fallbacks"] == "default"


async def test_fallbacks_can_be_disabled() -> None:
    from anthropic import omit

    provider, messages = _provider(_response(), use_fallbacks=False)
    await _call(provider)
    assert messages.kwargs["betas"] is omit and messages.kwargs["fallbacks"] is omit


async def test_refusal_raises_with_usage() -> None:
    details = SimpleNamespace(category="cyber", explanation="x")
    provider, _ = _provider(_response("refusal", None, stop_details=details))
    with pytest.raises(LLMRefusal) as exc:
        await _call(provider)
    assert "cyber" in exc.value.message
    assert exc.value.usage.llm_calls == 1


async def test_truncated_output_is_invalid() -> None:
    provider, _ = _provider(_response("max_tokens", None))
    with pytest.raises(LLMOutputInvalid, match="truncated"):
        await _call(provider)


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")
async def test_live_planner_call_returns_valid_plan() -> None:
    provider = AnthropicProvider(model="claude-opus-5-5", effort="low", max_output_tokens=4000)
    result = await provider.generate_structured(
        system="Split the topic into at most 3 research sub-questions with ids t1..t3.",
        prompt="Topic: RAM and power use of ESP32-S3 vs STM32H7 for TinyML",
        output_type=PlannerOutput,
        purpose="planner",
    )
    assert 1 <= len(result.output.subtasks) <= 6
    assert result.usage.cost_usd > 0
