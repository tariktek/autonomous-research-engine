"""Token / cost reservation for LLM calls (OR-04, SRS section 04: reserve before parallel calls).

Before a call the caller reserves its worst case (estimated input + max output tokens and the
matching cost). Parallel calls share one `LLMBudget`, so together they can never be granted more
than the run's remaining token and cost limits. After the call the reservation is settled with
the provider-reported usage. A refused reservation means: do not call the model.
"""

import asyncio
import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal

from app.llm.base import LLMError, estimate_cost
from app.schemas.common import Usage
from app.schemas.state import RunState

CHARS_PER_TOKEN = 3  # conservative estimate for mixed English/Turkish text and JSON


def estimate_tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // CHARS_PER_TOKEN + 16


class BudgetExhausted(LLMError):
    """The reservation was refused: the call would exceed the run's token or cost limit."""

    def __init__(self, message: str) -> None:
        super().__init__("budget_exhausted", message, retryable=False)


@dataclass(frozen=True)
class Reservation:
    id: int
    tokens: int
    cost_usd: Decimal


@dataclass
class LLMBudget:
    max_tokens: int
    max_cost_usd: Decimal
    model: str
    used: Usage = field(default_factory=Usage)  # usage committed before this budget existed
    spent: Usage = field(default_factory=Usage)  # usage settled through this budget
    _reserved_tokens: int = 0
    _reserved_cost: Decimal = Decimal("0")
    _open: dict[int, Reservation] = field(default_factory=dict)
    _ids: Iterator[int] = field(default_factory=itertools.count)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    exhausted_reason: str | None = None

    @classmethod
    def from_state(cls, state: RunState, model: str) -> "LLMBudget":
        return cls(
            max_tokens=state.limits.max_tokens,
            max_cost_usd=state.limits.max_cost_usd,
            model=model,
            used=state.usage,
        )

    @property
    def tokens_left(self) -> int:
        total = self.used.total_tokens + self.spent.total_tokens + self._reserved_tokens
        return max(0, self.max_tokens - total)

    @property
    def cost_left(self) -> Decimal:
        total = self.used.cost_usd + self.spent.cost_usd + self._reserved_cost
        return max(Decimal("0"), self.max_cost_usd - total)

    async def reserve(self, *, input_tokens: int, max_output_tokens: int) -> Reservation | None:
        tokens = input_tokens + max_output_tokens
        cost = estimate_cost(self.model, input_tokens, max_output_tokens)
        async with self._lock:
            if tokens > self.tokens_left:
                self.exhausted_reason = f"token limit reached ({self.max_tokens})"
                return None
            if cost > self.cost_left:
                self.exhausted_reason = f"cost limit reached ({self.max_cost_usd} USD)"
                return None
            res = Reservation(id=next(self._ids), tokens=tokens, cost_usd=cost)
            self._open[res.id] = res
            self._reserved_tokens += tokens
            self._reserved_cost += cost
            return res

    async def settle(self, reservation: Reservation, usage: Usage) -> None:
        """Release the reservation and record what the call really used (may exceed the
        estimate; the provider's number wins)."""
        async with self._lock:
            if self._open.pop(reservation.id, None) is None:
                return
            self._reserved_tokens -= reservation.tokens
            self._reserved_cost -= reservation.cost_usd
            self.spent = self.spent + usage
