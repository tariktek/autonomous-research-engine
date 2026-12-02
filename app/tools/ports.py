"""Ports for the Researcher's tools (search + fetch + extract). Agents depend on these, never on
httpx or a vendor SDK, so tests and the offline demo can swap in fakes.

Every tool call carries a `trace_id` (SRS §03 'Ortak sözleşme').
"""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from app.schemas.evidence import ExtractedDocument, FetchResult, SearchHit


@dataclass
class ToolError(Exception):
    """Base for tool failures. `code` is a short machine-readable reason."""

    code: str
    message: str
    retryable: bool = False

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class ToolBlocked(ToolError):
    """Refused by policy before or during the request: SSRF target, bad scheme, too many
    redirects, body over the size limit, disallowed content type (SEC-01, SEC-04)."""


class ToolTransient(ToolError):
    """Timeout / 429 / 5xx that is still failing after the bounded retries (OR-03)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, retryable=True)


class ToolPermanent(ToolError):
    """Non-retryable failure: persistent 4xx, auth error, malformed response (OR-03)."""


class ExtractionFailed(ToolError):
    """The document could not be turned into text (broken PDF, empty page, binary)."""


class SearchAdapter(Protocol):
    provider: str

    async def search(self, query: str, *, max_results: int, trace_id: UUID) -> list[SearchHit]:
        """Return up to `max_results` hits ranked from 1, or raise a ToolError subclass."""
        ...


class Fetcher(Protocol):
    async def fetch(self, url: str, *, trace_id: UUID) -> FetchResult:
        """Fetch `url` under the SSRF and size/time/redirect limits, or raise a ToolError."""
        ...


class Extractor(Protocol):
    def __call__(self, result: FetchResult) -> ExtractedDocument:
        """Turn fetched bytes into plain-text passages, or raise ExtractionFailed / ToolBlocked
        (unsupported content type)."""
        ...
