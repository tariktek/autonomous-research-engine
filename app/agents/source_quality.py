"""Source quality and date assessment (EV-03). Deterministic heuristics, no LLM.

Every decision is explained in `trust_reason` so a reader can see why a source was treated as
primary or secondary. A missing date stays unknown: it is never guessed (SRS §05).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

from app.schemas.evidence import ExtractedDocument, ExtractionMethod, SearchHit, SourceKind
from app.tools.urls import domain_of

MAX_TRUST_REASON = 500
MAX_DATE_REASON = 300
STALE_AFTER = timedelta(days=round(3 * 365.25))

PRIMARY_DOMAINS = (
    "arxiv.org",
    "doi.org",
    "ieee.org",
    "acm.org",
    "iso.org",
    "ietf.org",
    "rfc-editor.org",
    "w3.org",
    "nist.gov",
)
SECONDARY_DOMAINS = (
    "medium.com",
    "substack.com",
    "reddit.com",
    "stackexchange.com",
    "stackoverflow.com",
    "wikipedia.org",
    "quora.com",
    "news.ycombinator.com",
)
_PRIMARY_PATH = re.compile(r"/(docs|documentation|datasheets?|reference|manuals?|specs?)(/|$|\.)")
_SECONDARY_PATH = re.compile(r"/(blog|blogs|news)(/|$)")
_GOV = re.compile(r"(^|\.)gov(\.[a-z]{2})?$")
_EDU = re.compile(r"(^|\.)edu(\.[a-z]{2})?$")
_AC = re.compile(r"\.ac\.[a-z]{2}$")


@dataclass(frozen=True)
class SourceAssessment:
    kind: SourceKind
    trust_reason: str
    published_at: datetime | None
    date_reason: str


def _matches_domain(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


# Second-level labels under a 2-letter country TLD that are not registrable by themselves
# (example.co.uk, ox.ac.uk). A deliberately small approximation of the public suffix list.
_SHORT_SLDS = frozenset({"co", "com", "ac", "org", "gov", "edu", "net"})
_IP_LIKE = re.compile(r"^[0-9.]+$|:")


def registrable_domain(host: str) -> str:
    """Approximate registrable domain: the last two labels, or the last three when the TLD has
    two letters and the label before it is a short SLD (co/com/ac/org/gov/edu/net). IP literals
    are returned unchanged. Deterministic, no public suffix list."""
    h = host.lower().rstrip(".")
    if not h or _IP_LIKE.search(h):
        return h
    labels = h.split(".")
    n = 3 if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SHORT_SLDS else 2
    return ".".join(labels[-n:])


def same_site(url_a: str, url_b: str) -> bool:
    """True when both URLs have the same host or the same (approximate) registrable domain."""
    try:
        a, b = domain_of(url_a), domain_of(url_b)
    except ValueError:
        return False
    if not a or not b:
        return False
    return a == b or registrable_domain(a) == registrable_domain(b)


def preference_domain(pref: str) -> str | None:
    """Turn a user source preference into a domain, or None if it is not domain-like."""
    p = pref.strip().lower()
    if not p or " " in p:
        return None
    if "://" not in p:
        p = "//" + p
    host = domain_of(p)
    return host if "." in host else None


def matching_preference(url: str, preferences: Sequence[str]) -> str | None:
    host = domain_of(url)
    for pref in preferences:
        dom = preference_domain(pref)
        if dom is not None and _matches_domain(host, dom):
            return dom
    return None


def _classify(url: str, doc: ExtractedDocument | None) -> tuple[SourceKind, str]:
    """Domain rules first, then documentation / blog path rules. A PDF is not primary by
    itself (an attacker can host one anywhere); it only says so in the reason."""
    host = domain_of(url)
    path = urlsplit(url).path.lower()
    if _GOV.search(host):
        return SourceKind.PRIMARY, f"government domain ({host})"
    if _EDU.search(host) or _AC.search(host):
        return SourceKind.PRIMARY, f"academic domain ({host})"
    for dom in PRIMARY_DOMAINS:
        if _matches_domain(host, dom):
            return SourceKind.PRIMARY, f"standards/academic publisher domain ({dom})"
    for dom in SECONDARY_DOMAINS:
        if _matches_domain(host, dom):
            return SourceKind.SECONDARY, f"community/aggregator/blog domain ({dom})"
    if m := _PRIMARY_PATH.search(path):
        return SourceKind.PRIMARY, f"documentation path (/{m.group(1)}) on {host}"
    if host.startswith(("blog.", "news.")):
        return SourceKind.SECONDARY, f"blog/news subdomain ({host})"
    if m := _SECONDARY_PATH.search(path):
        return SourceKind.SECONDARY, f"blog/news path (/{m.group(1)}/) on {host}"
    if path.endswith(".pdf") or (doc is not None and doc.method == ExtractionMethod.PDF):
        # Anyone can host a PDF: the format alone does not make a source primary.
        return SourceKind.UNKNOWN, (
            f"PDF document on {host}; no primary domain or documentation path matched"
        )
    return SourceKind.UNKNOWN, f"no primary or secondary pattern matched for {host}"


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def assess_date(
    doc: ExtractedDocument | None, hit: SearchHit, now: datetime
) -> tuple[datetime | None, str]:
    if doc is not None and doc.published_at is not None:
        published, reason = doc.published_at, "from page metadata"
    elif hit.published_at is not None:
        published, reason = hit.published_at, "from search provider"
    else:
        return None, "unknown: no date in page metadata or search result"
    if _as_utc(now) - _as_utc(published) > STALE_AFTER:
        reason += "; older than 3 years; check currency"
    return published, reason[:MAX_DATE_REASON]


def assess_source(
    url: str,
    final_url: str | None,
    doc: ExtractedDocument | None,
    hit: SearchHit,
    preferences: Sequence[str],
    now: datetime,
) -> SourceAssessment:
    """Classify a source as PRIMARY / SECONDARY / UNKNOWN and explain why (EV-03)."""
    effective = final_url or url
    kind, why = _classify(effective, doc)
    parts = [f"{kind.value.lower()}: {why}"]
    if final_url and domain_of(final_url) != domain_of(url):
        parts.append(f"redirected from {domain_of(url)}")
    pref = matching_preference(effective, preferences) or matching_preference(url, preferences)
    if pref is not None:
        parts.append(f"matches user source preference ({pref})")
    if doc is None:
        parts.append("assessed from search result only (page text not read)")
    published, date_reason = assess_date(doc, hit, now)
    trust_reason = "; ".join(parts)
    if len(trust_reason) > MAX_TRUST_REASON:
        trust_reason = trust_reason[: MAX_TRUST_REASON - 3] + "..."
    return SourceAssessment(
        kind=kind, trust_reason=trust_reason, published_at=published, date_reason=date_reason
    )
