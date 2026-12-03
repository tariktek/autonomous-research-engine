"""Shared helpers for the claim extractor and the verifier (EV-04, EV-05, SEC-02).

- Passage selection: a sub-task's evidence is shown to the model as short handles E1..En
  (fetched passages first, newest research round first, each cut to ~1500 characters at a word
  boundary). The model never sees evidence UUIDs or URLs; code maps handles back.
- Quote matching: a quote counts only if it is a (case/whitespace-normalized) substring of the
  stored passage and long enough to say something (>= 20 characters and 4 words). URLs are
  redacted the same way on both sides, because prompts never show URLs.
- Number check: a SUPPORTED claim's numbers must appear in its supporting quotes, so a model
  steered by injected text cannot attach "10x faster" to an unrelated quote. Digits inside
  identifiers (ESP32-S3, H100) and years (19xx/20xx, often from page metadata) are exempt.
- `AnalysisGate`: the deterministic pre-call check (lease, cancel, time, sticky budget stop) that
  runs before every LLM call of the verifier node. The model never decides to continue.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel

from app.agents.untrusted import wrap
from app.graph.budget import Clock, utcnow
from app.graph.deps import AnalysisConfig
from app.graph.llm_budget import LLMBudget
from app.graph.store import RunStorePort
from app.llm.base import LLMAdapter
from app.schemas.claims import HANDLE_PATTERN
from app.schemas.evidence import EvidenceRecord, ExtractionMethod

NODE = "verifier"
PASSAGE_PROMPT_CHARS = 1500
MIN_QUOTE_CHARS = 20  # shorter quotes prove nothing ("the data", "42 mA")
MIN_QUOTE_WORDS = 4
MAX_QUOTE_CHARS = 1000  # ClaimEvidenceIn.quote limit
MAX_CONDITION_CHARS = 300
MAX_TEXT_CHARS = 1000
MAX_FOLLOWUPS = 2

_URL = re.compile(r"\b(?:https?|ftp)://\S+|\bwww\.\S+", re.IGNORECASE)
_WS = re.compile(r"\s+")
_HANDLE = re.compile(HANDLE_PATTERN)
_CODE_UNSAFE = re.compile(r"[^a-z0-9_.-]+")
# A number not glued to a preceding letter/digit: "42", "3.5", "1,000", "10x" -> 10; not ESP32.
_NUMBER = re.compile(r"(?<![A-Za-z0-9.,])\d+(?:[.,]\d+)*")
_YEAR = re.compile(r"(?:19|20)\d\d")
URL_PLACEHOLDER = "[link]"


# ------------------------------------------------------------------- text helpers


def redact_urls(text: str) -> str:
    return _URL.sub(URL_PLACEHOLDER, text)


def normalize(text: str) -> str:
    """Comparison form: NFKC, URLs redacted, case-folded, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", redact_urls(text)).strip().casefold()


def quote_in(quote: str, passage: str) -> bool:
    """True if `quote` appears verbatim (modulo case/whitespace) in `passage`."""
    q = normalize(quote)
    return (
        len(q) >= MIN_QUOTE_CHARS and len(q.split()) >= MIN_QUOTE_WORDS and q in normalize(passage)
    )


def numbers(text: str) -> set[str]:
    """Standalone numbers in `text` (NFKC, "," read as "."), years excluded."""
    found = {
        m.group(0).replace(",", ".") for m in _NUMBER.finditer(unicodedata.normalize("NFKC", text))
    }
    return {n for n in found if not _YEAR.fullmatch(n)}


def numbers_backed(claim_text: str, quotes: Sequence[str]) -> bool:
    """Every number of the claim occurs in at least one of the quotes."""
    backed: set[str] = set()
    for q in quotes:
        backed |= numbers(q)
    return numbers(claim_text) <= backed


def collapse(text: str) -> str:
    return _WS.sub(" ", text).strip()


def cut_words(text: str, limit: int) -> str:
    """Cut `text` to at most `limit` characters, at a word boundary when one is close."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    space = head.rfind(" ")
    return head[:space] if space >= limit // 2 else head


def show_handle(value: str) -> str:
    """Echo a model-produced handle in feedback only if it looks like a handle."""
    return value if _HANDLE.fullmatch(value) else "an unknown handle"


def safe_code(code: str) -> str:
    """Error codes are ours or the provider adapter's; keep them a short safe token anyway."""
    return _CODE_UNSAFE.sub("_", code.lower())[:64].strip("_") or "error"


def clean_followups(queries: Sequence[str]) -> list[str]:
    """≤2 stripped queries of 3..200 characters without URLs."""
    out: list[str] = []
    for q in queries:
        q = collapse(q)
        if not 3 <= len(q) <= 200 or "://" in q or _URL.search(q):
            continue
        if q not in out:
            out.append(q)
        if len(out) == MAX_FOLLOWUPS:
            break
    return out


# ---------------------------------------------------------------------- passages


class Passage(BaseModel):
    """One evidence row as shown to the model under `handle`."""

    handle: str
    record: EvidenceRecord
    shown: str  # URL-redacted, truncated text that went into the prompt

    @property
    def is_snippet(self) -> bool:
        return self.record.extraction_method == ExtractionMethod.SNIPPET

    @property
    def evidence_id(self) -> UUID:
        return self.record.id

    def block(self, nonce: str) -> str:
        published = self.record.published_at
        return wrap(
            self.handle,
            self.shown,
            nonce,
            method=self.record.extraction_method.value,
            date=published.date().isoformat() if published else "unknown",
        )


def select_passages(
    evidence: Sequence[EvidenceRecord], limit: int, chars: int = PASSAGE_PROMPT_CHARS
) -> list[Passage]:
    """`evidence` must already be ordered newest research round first. Fetched passages come
    before snippets (stable), at most `limit`, each cut to ~`chars` characters."""
    by_id: dict[UUID, EvidenceRecord] = {}
    for e in evidence:
        by_id.setdefault(e.id, e)  # first occurrence (newest round) wins
    unique = list(by_id.values())
    ordered = sorted(unique, key=lambda e: e.extraction_method == ExtractionMethod.SNIPPET)
    return [
        Passage(
            handle=f"E{i}", record=rec, shown=cut_words(collapse(redact_urls(rec.passage)), chars)
        )
        for i, rec in enumerate(ordered[:limit], start=1)
    ]


def evidence_section(passages: Sequence[Passage], nonce: str) -> str:
    return "\n".join(p.block(nonce) for p in passages)


# -------------------------------------------------------------------- run control


class StopKind(StrEnum):
    CANCELLED = "cancelled"
    BUDGET = "budget_exhausted"
    TIME = "time_limit"


class AnalysisGate:
    """Checked before every LLM call. A stop is sticky: once cancel, time or budget stopped the
    node, no later call is attempted (UI-05, OR-04). LeaseLost from the store propagates."""

    def __init__(
        self,
        *,
        run_id: UUID,
        store: RunStorePort,
        deadline: datetime | None,
        max_seconds: int,
        clock: Clock = utcnow,
    ) -> None:
        self.run_id = run_id
        self.store = store
        self.deadline = deadline
        self.max_seconds = max_seconds
        self.clock = clock
        self.stopped: StopKind | None = None
        self.reason: str | None = None

    @classmethod
    def for_run(
        cls,
        *,
        run_id: UUID,
        store: RunStorePort,
        started_at: datetime | None,
        max_seconds: int,
        clock: Clock = utcnow,
    ) -> "AnalysisGate":
        deadline = started_at + timedelta(seconds=max_seconds) if started_at else None
        return cls(
            run_id=run_id, store=store, deadline=deadline, max_seconds=max_seconds, clock=clock
        )

    def halt(self, kind: StopKind, reason: str) -> StopKind:
        if self.stopped is None:
            self.stopped, self.reason = kind, reason
        return self.stopped

    def halt_budget(self, reason: str | None) -> StopKind:
        return self.halt(StopKind.BUDGET, reason or "LLM budget exhausted")

    def time_left(self) -> bool:
        return self.deadline is None or self.clock() < self.deadline

    async def check(self) -> StopKind | None:
        if self.stopped is not None:
            return self.stopped
        control = await self.store.check_control(self.run_id)  # raises LeaseLost
        if control.cancel_requested:
            return self.halt(StopKind.CANCELLED, "cancel requested")
        if not self.time_left():
            return self.halt(StopKind.TIME, f"time limit reached ({self.max_seconds}s)")
        return None


@dataclass(frozen=True)
class AnalysisContext:
    """What the extractor and verifier may use: the LLM (through one shared budget) and the run
    gate. No search, fetch, filesystem or store writes."""

    run_id: UUID
    llm: LLMAdapter
    budget: LLMBudget
    gate: AnalysisGate
    config: AnalysisConfig
    retries: int
    round: int
    language: str
