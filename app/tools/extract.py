"""Turn fetched bytes into plain-text passages (EV-02, SEC-04).

HTML is parsed with the stdlib parser and reduced to visible text: scripts, styles, embedded
objects, forms, navigation chrome, comments and hidden elements are dropped before any text is
read. PDFs are read with pypdf's text extraction only (annotations, actions, JavaScript and
attachments are never touched). Nothing here executes or renders content.

Locators:  HTML `h:<heading>|c<i>@<offset>` (or `c<i>@<offset>`), PDF `p<page>|c<i>@<offset>`,
text `c<i>@<offset>`; offsets index the full extracted text (paragraphs joined by a blank line).

Resource bounds (SEC-04): every step is linear in the input; HTML parsing stops at
`MAX_HTML_ELEMENTS` / `MAX_HTML_DEPTH` (`document_too_complex`); pypdf runs under a tightened
`Configuration` plus per-page / per-document content and time budgets; at most `MAX_TEXT_CHARS`
characters are kept (`text_truncated` warning). These bound the common cases; the hard wall-clock
and memory bound is the isolated worker process in `app.tools.extract_isolated`.
"""

import codecs
import io
import logging
import re
import time
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, PageElement, PreformattedString, Tag
from pypdf import PdfReader, apply_configuration
from pypdf.errors import LimitReachedError, PyPdfError

from app.schemas.evidence import (
    MAX_PASSAGE_CHARS,
    ExtractedDocument,
    ExtractionMethod,
    FetchResult,
    PassageIn,
)
from app.textsafe import strip_unsafe
from app.tools.ports import ExtractionFailed, Extractor, ToolBlocked
from app.tools.urls import safe_token, text_hash

if TYPE_CHECKING:
    from app.config import Settings

log = logging.getLogger(__name__)

MAX_PDF_PAGES = 300
MIN_PASSAGE_CHARS = 100
MAX_TEXT_CHARS = 500_000  # kept per document; the rest is dropped with a warning
# HTML: start tags and open-element depth while parsing. Large reference pages (long Wikipedia
# articles) reach 30-50k elements; html.parser nests unclosed <p>/<li>/<td>, so old hand-written
# pages get deep without being hostile.
MAX_HTML_ELEMENTS = 50_000
MAX_HTML_DEPTH = 1_000
# PDF: decoded /Contents bytes per page (larger pages are skipped with a warning) and per
# document, and a soft time budget after which no further pages are read (partial text +
# warning). Text extraction costs up to ~11 s per decoded MB of hostile content; text pages are
# typically 5-100 KB.
MAX_PDF_PAGE_CONTENT_BYTES = 512_000
MAX_PDF_CONTENT_BYTES = 8_000_000
PDF_TIME_BUDGET_SECONDS = 8.0
_PDF_STREAM_MAX_BYTES = 16_000_000
_PDF_LIMITS: dict[str, Any] = {
    # pypdf defaults: 75 MB per decoded stream, 300 MB decoding work, 2M parse tokens per stream.
    "maximum_declared_stream_length": _PDF_STREAM_MAX_BYTES,
    "array_based_stream_maximum_output_length": _PDF_STREAM_MAX_BYTES,
    "zlib_maximum_output_length": _PDF_STREAM_MAX_BYTES,
    "lzw_maximum_output_length": _PDF_STREAM_MAX_BYTES,
    "run_length_maximum_output_length": _PDF_STREAM_MAX_BYTES,
    "brotli_maximum_output_length": _PDF_STREAM_MAX_BYTES,
    "jbig2_maximum_output_length": _PDF_STREAM_MAX_BYTES,
    "image_maximum_buffer_size": _PDF_STREAM_MAX_BYTES,
    "zlib_maximum_recovery_input_length": 2_000_000,
    "stream_decoding_work_maximum_length": 2 * _PDF_STREAM_MAX_BYTES,
    "stream_parsing_work_maximum_count": 300_000,
    "xform_maximum_invocations_per_extraction": 200,
    "xmp_maximum_input_length": 1_000_000,
    "embedded_files_maximum_count": 0,
    "jbig2dec_binary": None,  # never spawn an external decoder
}
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_PARA_SEP = "\n\n"

_DROP_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "iframe",
    "frame",
    "frameset",
    "object",
    "embed",
    "applet",
    "svg",
    "math",
    "canvas",
    "form",
    "button",
    "select",
    "textarea",
    "input",
    "dialog",
    "nav",
    "header",
    "footer",
    "aside",
    "link",
    "meta",
    "base",
)
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Text is grouped by its nearest block ancestor; the first group is what the spec calls content
# blocks, the second catches text placed directly in layout containers.
_BLOCKS = _HEADINGS | frozenset({"p", "li", "td", "th", "pre", "blockquote"})
_CONTAINERS = frozenset(
    {
        "div",
        "section",
        "article",
        "main",
        "body",
        "dd",
        "dt",
        "dl",
        "figcaption",
        "caption",
        "address",
        "summary",
        "details",
        "table",
        "tr",
        "ul",
        "ol",
        "html",
    }
)
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_WS = re.compile(r"\s+")
_BLANK_LINES = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+")
_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_.:-]+)""", re.I)

_DATE_META = (
    ("property", "article:published_time"),
    ("property", "og:published_time"),
    ("name", "article:published_time"),
    ("name", "date"),
    ("name", "dc.date"),
    ("name", "dc.date.issued"),
    ("name", "dcterms.date"),
    ("name", "pubdate"),
    ("name", "publish-date"),
    ("itemprop", "datePublished"),
)


@dataclass(frozen=True)
class _Para:
    text: str
    heading: str | None = None  # nearest heading at or before this paragraph (HTML)
    page: int | None = None  # 1-based page (PDF)
    is_heading: bool = False


# ------------------------------------------------------------------------- public API


def extract_document(result: FetchResult, *, passage_chars: int = 1200) -> ExtractedDocument:
    """Extract text and passages from a fetched document, or raise `ExtractionFailed` /
    `ToolBlocked("content_type")`. In-process: production code runs it through
    `IsolatedExtractor` (separate process, hard timeout)."""
    ctype = result.content_type.split(";", 1)[0].strip().lower()
    warnings: list[str] = []
    title: str | None = None
    canonical: str | None = None
    published: datetime | None = None
    budget = _TextBudget(MAX_TEXT_CHARS)
    if ctype in _HTML_TYPES:
        method = ExtractionMethod.HTML
        title, canonical, published, paras = _extract_html(result.body, result.final_url, budget)
    elif ctype == "application/pdf":
        method = ExtractionMethod.PDF
        title, paras = _extract_pdf(result.body, warnings, budget)
    elif ctype == "text/plain":
        method = ExtractionMethod.TEXT
        paras = []
        for chunk in _split_paragraphs(decode_bytes(result.body)):
            kept = budget.take(chunk)
            if kept:
                paras.append(_Para(kept))
            if budget.exhausted:
                break
    else:
        raise ToolBlocked("content_type", f"cannot extract {safe_token(ctype)}")

    if budget.truncated:
        warnings.append(f"text_truncated:{budget.limit}")
    paras = [p for p in paras if p.text]
    if not paras:
        raise ExtractionFailed("empty_document", "no text could be extracted")
    full_text = _PARA_SEP.join(p.text for p in paras)
    passages = _chunk(paras, method, max(MIN_PASSAGE_CHARS, min(passage_chars, MAX_PASSAGE_CHARS)))
    return ExtractedDocument(
        method=method,
        title=title,
        canonical_url=canonical,
        published_at=published,
        content_hash=text_hash(full_text),
        passages=passages,
        warnings=warnings,
    )


def make_extractor(settings: "Settings") -> Extractor:
    """In-process extractor without isolation (unit tests, trusted input). Production code uses
    `app.tools.factory.build_extractor`."""
    return partial(extract_document, passage_chars=settings.research_passage_chars)


class _TextBudget:
    """Caps the total number of extracted characters across all paragraphs."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self.truncated = False

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit

    def take(self, text: str) -> str:
        room = self.limit - self.used
        if room <= 0:
            self.truncated = self.truncated or bool(text)
            return ""
        if len(text) > room:
            self.truncated = True
            text = text[:room].rstrip()
        self.used += len(text)
        return text


# --------------------------------------------------------------------------- decoding


def decode_bytes(body: bytes, *, sniff_meta: bool = False) -> str:
    """BOM first, then (for HTML) a `<meta charset>` in the first 4 KB, else UTF-8; never
    fails: undecodable bytes become U+FFFD."""
    for bom, enc in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if body.startswith(bom):
            return body.decode(enc, errors="replace")
    encoding = "utf-8"
    if sniff_meta:
        match = _META_CHARSET.search(body[:4096])
        if match:
            try:
                encoding = codecs.lookup(match.group(1).decode("ascii")).name
            except (LookupError, UnicodeDecodeError):
                encoding = "utf-8"
    return body.decode(encoding, errors="replace")


def _collapse(text: str) -> str:
    return _WS.sub(" ", strip_unsafe(text)).strip()


def _split_paragraphs(text: str) -> list[str]:
    return [c for c in (_collapse(b) for b in _BLANK_LINES.split(text)) if c]


# ------------------------------------------------------------------------------- HTML


class _TooComplex(Exception):
    pass


class _BoundedSoup(BeautifulSoup):
    """html.parser soup that stops building at `MAX_HTML_ELEMENTS` elements or nesting depth
    `MAX_HTML_DEPTH`. The check runs while parsing, so a hostile page cannot make us allocate
    millions of Tag objects first."""

    def reset(self) -> None:
        super().reset()
        self._start_tags = 0

    def handle_starttag(self, *args: Any, **kwargs: Any) -> Tag | None:
        self._start_tags += 1
        if self._start_tags > MAX_HTML_ELEMENTS or len(self.tagStack) > MAX_HTML_DEPTH:
            raise _TooComplex
        return super().handle_starttag(*args, **kwargs)


def _parse_html(text: str) -> BeautifulSoup:
    try:
        return _BoundedSoup(text, "html.parser")
    except _TooComplex:
        raise ExtractionFailed(
            "document_too_complex",
            f"HTML exceeds {MAX_HTML_ELEMENTS} elements or nesting depth {MAX_HTML_DEPTH}",
        ) from None


def _extract_html(
    body: bytes, base_url: str, budget: _TextBudget
) -> tuple[str | None, str | None, datetime | None, list[_Para]]:
    soup = _parse_html(decode_bytes(body, sniff_meta=True))

    title = None
    if soup.title is not None:
        title = _collapse(soup.title.get_text()) or None
    canonical = _canonical(soup, base_url)
    published = _published(soup)

    # Drop everything that is not readable content before reading any text.
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in soup.find_all(["title", *_DROP_TAGS]):
        tag.decompose()
    for tag in soup.find_all(_is_hidden):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with(" ")

    paras: list[_Para] = []
    heading: str | None = None
    for block, text in _html_blocks(soup):
        text = budget.take(text)
        if not text:
            break
        if block.name in _HEADINGS:
            heading = text
            paras.append(_Para(text, heading=heading, is_heading=True))
        else:
            paras.append(_Para(text, heading=heading))
        if budget.exhausted:
            break
    return title, canonical, published, paras


def _is_hidden(tag: Tag) -> bool:
    if tag.has_attr("hidden"):
        return True
    if str(tag.get("aria-hidden", "")).lower() == "true":
        return True
    return bool(_HIDDEN_STYLE.search(str(tag.get("style", ""))))


def _html_blocks(soup: BeautifulSoup) -> Iterator[tuple[Tag, str]]:
    """Visible text in document order, grouped by nearest block ancestor. A new group starts
    whenever the block changes, so text around a nested block becomes its own paragraph.

    One iterative top-down walk that carries the nearest block down the tree: O(elements) and
    independent of nesting depth (walking up from every text node was O(n^2))."""
    current: Tag | None = None
    parts: list[str] = []
    stack: list[tuple[PageElement, Tag]] = [(child, soup) for child in reversed(soup.contents)]
    while stack:
        node, block = stack.pop()
        if isinstance(node, Tag):
            inner = node if (node.name in _BLOCKS or node.name in _CONTAINERS) else block
            stack.extend((child, inner) for child in reversed(node.contents))
            continue
        if not isinstance(node, NavigableString) or isinstance(node, PreformattedString):
            continue
        if block is not current:
            if current is not None:
                text = _collapse("".join(parts))
                if text:
                    yield current, text
            current, parts = block, []
        parts.append(str(node))
    if current is not None:
        text = _collapse("".join(parts))
        if text:
            yield current, text


def _canonical(soup: BeautifulSoup, base_url: str) -> str | None:
    for link in soup.find_all("link", href=True):
        rel = link.get("rel")
        rels = [str(r) for r in rel] if isinstance(rel, list) else str(rel or "").split()
        if "canonical" not in (r.lower() for r in rels):
            continue
        href = str(link["href"]).strip()
        absolute = urljoin(base_url, href)
        parts = urlsplit(absolute)
        if parts.scheme in ("http", "https") and parts.hostname:
            return absolute
        return None
    return None


def _published(soup: BeautifulSoup) -> datetime | None:
    for attr, value in _DATE_META:
        for meta in soup.find_all("meta"):
            key = meta.get(attr)
            if key is not None and str(key).lower() == value.lower():
                parsed = parse_date(str(meta.get("content", "")))
                if parsed is not None:
                    return parsed
    for tag in soup.find_all(itemprop="datePublished"):
        parsed = parse_date(str(tag.get("datetime") or tag.get("content") or tag.get_text()))
        if parsed is not None:
            return parsed
    time_tag = soup.find("time", attrs={"datetime": True})
    if isinstance(time_tag, Tag):
        return parse_date(str(time_tag["datetime"]))
    return None


def parse_date(value: str) -> datetime | None:
    """ISO 8601 (with or without time / zone) or RFC 2822 → aware UTC datetime, else None.
    Naive values are taken as UTC."""
    value = value.strip()
    if not value:
        return None
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    parsed = parsed.astimezone(UTC)
    if not 1900 <= parsed.year <= datetime.now(UTC).year + 1:
        return None
    return parsed


# -------------------------------------------------------------------------------- PDF


def _pdf_limits() -> AbstractContextManager[object]:
    """Tightened pypdf limits for the current context only (pypdf keeps its configuration in a
    ContextVar, so this is thread-safe and does not leak into other code)."""
    return apply_configuration(**_PDF_LIMITS)


def _page_content_size(page: Any) -> int:
    """Decoded size of the page's /Contents (decoding is bounded by `_PDF_LIMITS`; the
    expensive operator parsing happens only later, in `extract_text`)."""
    contents = page.get_contents()
    return 0 if contents is None else len(contents.get_data() or b"")


def _extract_pdf(
    body: bytes,
    warnings: list[str],
    budget: _TextBudget,
    *,
    time_budget: float | None = None,
) -> tuple[str | None, list[_Para]]:
    if time_budget is None:
        time_budget = PDF_TIME_BUDGET_SECONDS
    started = time.monotonic()
    paras: list[_Para] = []
    empty_pages = 0
    skipped_pages = 0
    try:
        with _pdf_limits():
            reader = PdfReader(io.BytesIO(body), strict=False)
            if reader.is_encrypted:
                raise ExtractionFailed("pdf_encrypted", "encrypted PDF")
            pages = reader.pages
            n_pages = len(pages)
            if n_pages > MAX_PDF_PAGES:
                warnings.append(f"pdf_pages_truncated:{MAX_PDF_PAGES}/{n_pages}")
            content_total = 0
            for index in range(min(n_pages, MAX_PDF_PAGES)):
                if time.monotonic() - started > time_budget:
                    warnings.append(f"pdf_time_budget:{index}/{n_pages}_pages")
                    break
                page = pages[index]
                try:
                    size = _page_content_size(page)
                    if size > MAX_PDF_PAGE_CONTENT_BYTES:
                        skipped_pages += 1
                        continue
                    content_total += size
                    if content_total > MAX_PDF_CONTENT_BYTES:
                        warnings.append(f"pdf_content_budget:{index}/{n_pages}_pages")
                        break
                    page_text = page.extract_text() or ""
                except LimitReachedError:  # one oversized page must not lose the others
                    skipped_pages += 1
                    continue
                chunks = _split_paragraphs(page_text)
                if not chunks:
                    empty_pages += 1
                for chunk in chunks:
                    kept = budget.take(chunk)
                    if kept:
                        paras.append(_Para(kept, page=index + 1))
                if budget.exhausted:
                    break
            title = _pdf_title(reader)
    except ExtractionFailed:
        raise
    except Exception as exc:  # hostile input into a third-party parser: any failure = broken
        reason = f"PDF could not be read ({type(exc).__name__})"
        raise ExtractionFailed("pdf_broken", reason) from exc
    if skipped_pages:
        warnings.append(f"pdf_pages_too_large:{skipped_pages}_pages")
    if not paras:
        if skipped_pages:
            raise ExtractionFailed("document_too_complex", "PDF page content over the limit")
        raise ExtractionFailed("pdf_no_text", "PDF has no text layer")
    if empty_pages:
        warnings.append(f"pdf_text_layer_missing:{empty_pages}_pages")
    return title, paras


def _pdf_title(reader: PdfReader) -> str | None:
    try:
        meta = reader.metadata
    except (PyPdfError, ValueError, TypeError, KeyError):
        return None
    if meta is None or not meta.title:
        return None
    return _collapse(str(meta.title))[:300] or None


# --------------------------------------------------------------------------- chunking


def _split_long(text: str, limit: int) -> list[tuple[int, int]]:
    """(start, end) spans of `text`, each at most `limit` chars, cut at a sentence end, else at
    a space, else hard. Spans never start or end with whitespace."""
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(text)
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break
        if n - start <= limit:
            end = n
        else:
            window = text[start : start + limit]
            cut = 0
            for m in _SENTENCE_END.finditer(window):
                cut = m.end()
            if cut < limit // 3:
                space = window.rfind(" ")
                cut = space if space > limit // 3 else limit
            end = start + cut
        while end > start and text[end - 1].isspace():
            end -= 1
        spans.append((start, end))
        start = end
    return spans


def _units(paras: Iterable[_Para], limit: int) -> Iterator[tuple[_Para, int, int]]:
    """(paragraph, start, end) in full-text offsets; long paragraphs are pre-split."""
    offset = 0
    for para in paras:
        if len(para.text) <= limit:
            yield para, offset, offset + len(para.text)
        else:
            for s, e in _split_long(para.text, limit):
                yield para, offset + s, offset + e
        offset += len(para.text) + len(_PARA_SEP)


def _chunk(paras: list[_Para], method: ExtractionMethod, limit: int) -> list[PassageIn]:
    full_text = _PARA_SEP.join(p.text for p in paras)
    groups: list[tuple[_Para, int, int]] = []  # first para of chunk, start, end
    current: tuple[_Para, int, int] | None = None
    for para, start, end in _units(paras, limit):
        if current is not None:
            first, c_start, _ = current
            breaks = (
                end - c_start > limit
                or para.is_heading
                or (method is ExtractionMethod.PDF and para.page != first.page)
            )
            if not breaks:
                current = (first, c_start, end)
                continue
            groups.append(current)
        current = (para, start, end)
    if current is not None:
        groups.append(current)

    passages: list[PassageIn] = []
    for index, (first, start, end) in enumerate(groups):
        text = full_text[start:end]
        passages.append(
            PassageIn(
                locator=_locator(method, first, index, start),
                text=text,
                passage_hash=text_hash(text),
                char_start=start,
                char_end=end,
            )
        )
    return passages


def _locator(method: ExtractionMethod, para: _Para, index: int, offset: int) -> str:
    base = f"c{index}@{offset}"
    if method is ExtractionMethod.PDF and para.page is not None:
        return f"p{para.page}|{base}"
    if method is ExtractionMethod.HTML and para.heading:
        heading = para.heading.replace("|", "/")[:60].strip()
        return f"h:{heading}|{base}"
    return base
