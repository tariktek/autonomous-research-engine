"""Structured LLM call with bounded validation retries (SRS §03).

If the model output fails schema or domain validation, the call is repeated with the validation
error appended as feedback, at most `retries` extra times. Usage of every attempt is counted.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMAdapter, LLMError, LLMOutputInvalid
from app.schemas.common import Usage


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
) -> tuple[R, Usage, int]:
    """Return (validated result, total usage, attempts) or raise StructuredCallError."""
    usage = Usage()
    feedback = ""
    last_error: LLMError | None = None
    for attempt in range(1, retries + 2):
        try:
            result = await llm.generate_structured(
                system=system,
                prompt=prompt + feedback,
                output_type=output_type,
                purpose=purpose,
            )
        except LLMOutputInvalid as exc:
            usage = usage + exc.usage
            last_error = exc
            feedback = _feedback(exc.message)
            continue
        except LLMError as exc:
            # Transient errors were already retried by the provider; refusals and permanent
            # errors are not worth repeating here.
            usage = usage + exc.usage
            raise StructuredCallError(exc, usage, attempt) from exc

        usage = usage + result.usage
        try:
            return validate(result.output), usage, attempt
        except (ValueError, ValidationError) as exc:
            last_error = LLMOutputInvalid("domain_validation", str(exc)[:500])
            feedback = _feedback(last_error.message)

    assert last_error is not None
    raise StructuredCallError(last_error, usage, retries + 1)


def _feedback(message: str) -> str:
    return (
        "\n\nYour previous answer was rejected by validation:\n"
        f"{message[:500]}\n"
        "Return a corrected answer that satisfies every constraint."
    )
