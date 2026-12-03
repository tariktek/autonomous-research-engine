"""Source and evidence contracts (SRS §05: EV-01, EV-02, EV-03).

Flow: SearchAdapter → `SearchHit` → Fetcher → `FetchResult` → Extractor → `ExtractedDocument`
→ the Researcher assesses quality and builds a `SourceIn` + `PassageIn`s → the evidence store
dedups them and returns `SourceRecord` / evidence ids. Every factual claim written later must
point at one of these evidence ids; nothing here comes from the model.
"""

from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import ErrorInfo, Usage
from app.textsafe import strip_unsafe_opt

MAX_PASSAGE_CHARS = 2000


class SourceStatus(StrEnum):
    """How much of a source we could actually read (SRS §05, evidence object note)."""

    FETCHED = "FETCHED"  # full text extracted
    SNIPPET_ONLY = "SNIPPET_ONLY"  # only the search snippet; never enough for a firm claim
    UNREACHABLE = "UNREACHABLE"  # timeout, 4xx/5xx after retries, paywall, broken PDF
    BLOCKED = "BLOCKED"  # refused by policy (SSRF, scheme, size, content type)


class SourceKind(StrEnum):
    PRIMARY = "PRIMARY"  # official docs, datasheets, standards, papers, first-party data
    SECONDARY = "SECONDARY"  # news, blogs, reviews, aggregators
    UNKNOWN = "UNKNOWN"


class ExtractionMethod(StrEnum):
    HTML = "html"
    PDF = "pdf"
    TEXT = "text"
    SNIPPET = "snippet"


# ----------------------------------------------------------------- tool-level values


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str
    title: str = ""
    snippet: str = ""
    published_at: datetime | None = None
    provider: str
    query: str
    rank: int = Field(ge=1)
    score: float | None = None


class FetchResult(BaseModel):
    """Bytes returned by `safe_fetch` after every policy check passed (SEC-01, SEC-04)."""

    model_config = ConfigDict(frozen=True)

    requested_url: str
    final_url: str
    status_code: int
    content_type: str  # lower-cased media type without parameters, e.g. "text/html"
    body: bytes
    redirects: list[str] = Field(default_factory=list)
    retrieved_at: datetime
    elapsed_ms: int = 0


class PassageIn(BaseModel):
    """One passage cut from a document (EV-02)."""

    model_config = ConfigDict(frozen=True)

    locator: str = Field(
        min_length=1, max_length=300, description="page / heading / char offset, e.g. 'p3#c2'"
    )
    text: str = Field(min_length=1, max_length=MAX_PASSAGE_CHARS)
    passage_hash: str = Field(pattern=r"^[0-9a-f]{64}$", description="sha256 of normalized text")
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)


class ExtractedDocument(BaseModel):
    """Plain text pulled out of a fetched document. No markup, scripts or active content."""

    model_config = ConfigDict(frozen=True)

    method: ExtractionMethod
    title: str | None = None
    canonical_url: str | None = None  # from <link rel=canonical>, if any
    published_at: datetime | None = None  # from page metadata, if any
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$", description="sha256 of extracted text")
    passages: list[PassageIn]
    warnings: list[str] = Field(default_factory=list)  # e.g. "pdf_text_layer_missing"


# ------------------------------------------------------------- what the store keeps


class SourceIn(BaseModel):
    """A source as the Researcher submits it to the evidence store (EV-01, EV-03)."""

    url: str  # URL from the search hit (store normalizes it)
    final_url: str | None = None  # after redirects
    canonical_url: str | None = None
    title: str | None = None
    provider: str  # search provider that surfaced it
    query: str
    status: SourceStatus
    kind: SourceKind = SourceKind.UNKNOWN
    trust_reason: str = Field(max_length=500)
    published_at: datetime | None = None
    date_reason: str = Field(
        max_length=300, description="where the date came from, or why it is unknown"
    )
    retrieved_at: datetime
    content_type: str | None = None
    content_hash: str | None = None
    extraction_method: ExtractionMethod | None = None
    error_code: str | None = None  # why UNREACHABLE / BLOCKED

    @field_validator("title", mode="before")
    @classmethod
    def _clean_title(cls, value: object) -> object:
        """Search/page titles lose control and format characters (SEC-02)."""
        return strip_unsafe_opt(value) if isinstance(value, str) else value


class SourceRecord(SourceIn):
    id: UUID
    run_id: UUID
    normalized_url: str


class EvidenceRecord(BaseModel):
    """Evidence object from SRS §05 (evidence_id, source_id, passage, locator, ...)."""

    id: UUID
    run_id: UUID
    source_id: UUID
    task_key: str
    passage: str
    locator: str
    passage_hash: str
    content_hash: str | None
    extraction_method: ExtractionMethod
    retrieved_at: datetime
    published_at: datetime | None
    trust_reason: str


class TaskResearchResult(BaseModel):
    """Outcome of researching one sub-task in one research round; stored per
    (task_key, round) in the task_results table so a resumed researcher node does not redo
    finished tasks (OR-02)."""

    task_key: str
    round: int = Field(default=0, ge=0)  # research round that produced it (see RunState.round)
    status: Literal["DONE", "FAILED"]
    queries: list[str] = Field(default_factory=list)
    source_ids: list[UUID] = Field(default_factory=list)
    evidence_ids: list[UUID] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    errors: list[ErrorInfo] = Field(default_factory=list)
    note: str | None = None  # e.g. "only snippets found", "tool budget exhausted"


# ------------------------------------------------------------------- public API


class SourceOut(BaseModel):
    id: UUID
    url: str
    final_url: str | None
    title: str | None
    status: SourceStatus
    kind: SourceKind
    trust_reason: str
    published_at: datetime | None
    date_reason: str
    retrieved_at: datetime


class EvidenceOut(BaseModel):
    id: UUID
    task_key: str
    passage: str
    locator: str
    passage_hash: str
    extraction_method: ExtractionMethod
    retrieved_at: datetime
    source: SourceOut


class EvidencePage(BaseModel):
    run_id: UUID
    items: list[EvidenceOut]
    next_cursor: str | None  # opaque; pass back as ?cursor=
