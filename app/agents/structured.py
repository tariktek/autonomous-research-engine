"""Structured LLM call with bounded validation retries (SRS §03).

If the model output fails schema or domain validation, the call is repeated with the validation
error appended as feedback, at most `retries` extra times. Usage of every attempt is counted.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from app.graph.llm_budget import BudgetExhausted, LLMBudget, estimate_tokens
from app.llm.base import LLMAdapter, LLMError, LLMOutputInvalid
from app.schemas.common import Usage

DEFAULT_MAX_OUTPUT_TOKENS = 2000


@dataclass
class StructuredCallError(Exception):
    error: LLMError
    usage: Usage
    attempts: int


async def call_structured[T: BaseModel, R](
    llm: LLMAdapter,
    *,
    system: str,
    prompt: str,
    output_type: type[T],
    purpose: str,
    validate: Callable[[T], R],
    retries: int,
    budget: LLMBudget | None = None,
    max_tokens: int | None = None,
) -> tuple[R, Usage, int]:
    """Return (validated result, total usage, attempts) or raise StructuredCallError.

    With `budget`, every attempt first reserves its worst case (estimated input + `max_tokens`
    output); a refused reservation raises StructuredCallError(BudgetExhausted) without calling
    the model (OR-04). Usage of every attempt is settled into the budget.
    """
    usage = Usage()
    feedback = ""
    last_error: LLMError | None = None
    for attempt in range(1, retries + 2):
        full_prompt = prompt + feedback
        reservation = None
        if budget is not None:
            reservation = await budget.reserve(
                input_tokens=estimate_tokens(system, full_prompt),
                max_output_tokens=max_tokens or DEFAULT_MAX_OUTPUT_TOKENS,
            )
            if reservation is None:
                exhausted = BudgetExhausted(budget.exhausted_reason or "budget exhausted")
                raise StructuredCallError(exhausted, usage, attempt - 1)
        try:
            result = await llm.generate_structured(
                system=system,
                prompt=full_prompt,
                output_type=output_type,
                purpose=purpose,
                max_tokens=max_tokens,
            )
        except LLMOutputInvalid as exc:
            usage = usage + exc.usage
            if budget is not None and reservation is not None:
                await budget.settle(reservation, exc.usage)
            last_error = exc
            feedback = _feedback(exc.message)
            continue
        except LLMError as exc:
            # Transient errors were already retried by the provider; refusals and permanent
            # errors are not worth repeating here.
            usage = usage + exc.usage
            if budget is not None and reservation is not None:
                await budget.settle(reservation, exc.usage)
            raise StructuredCallError(exc, usage, attempt) from exc

        usage = usage + result.usage
        if budget is not None and reservation is not None:
            await budget.settle(reservation, result.usage)
        try:
            return validate(result.output), usage, attempt
        except (ValueError, ValidationError) as exc:
            last_error = LLMOutputInvalid("domain_validation", _describe(exc)[:500])
            feedback = _feedback(last_error.message)

    assert last_error is not None
    raise StructuredCallError(last_error, usage, retries + 1)


def _describe(exc: ValueError | ValidationError) -> str:
    """Feedback text without the model's own input values: a pydantic error lists only field
    locations and messages (its str() would echo injection-shaped input outside the untrusted
    framing). Our own ValueErrors name handles only via `show_handle`."""
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_input=False, include_url=False)[:8]
        )
    return str(exc)


def _feedback(message: str) -> str:
    return (
        "\n\nYour previous answer was rejected by validation:\n"
        f"{message[:500]}\n"
        "Return a corrected answer that satisfies every constraint."
    )
