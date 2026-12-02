"""EV-03: deterministic source quality and date assessment with explained decisions."""

from datetime import UTC, datetime

import pytest

from app.agents.source_quality import (
    assess_source,
    matching_preference,
    preference_domain,
    registrable_domain,
    same_site,
)
from app.schemas.evidence import ExtractedDocument, ExtractionMethod, SearchHit, SourceKind

NOW = datetime(2026, 12, 2, tzinfo=UTC)


def _hit(url: str, published_at: datetime | None = None) -> SearchHit:
    return SearchHit(url=url, provider="fake", query="q", rank=1, published_at=published_at)


def _doc(
    method: ExtractionMethod = ExtractionMethod.HTML, published_at: datetime | None = None
) -> ExtractedDocument:
    return ExtractedDocument(
        method=method, content_hash="a" * 64, passages=[], published_at=published_at
    )


def _assess(url: str, *, doc=None, hit=None, prefs=(), final_url=None):  # type: ignore[no-untyped-def]
    return assess_source(url, final_url, doc, hit or _hit(url), list(prefs), NOW)


@pytest.mark.parametrize(
    "url,fragment",
    [
        ("https://www.nist.gov/pubs/x", "government domain"),
        ("https://data.gov.uk/dataset", "government domain"),
        ("https://cs.stanford.edu/paper", "academic domain"),
        ("https://www.ox.ac.uk/research", "academic domain"),
        ("https://arxiv.org/abs/2401.00001", "arxiv.org"),
        ("https://ieeexplore.ieee.org/document/1", "ieee.org"),
        ("https://www.rfc-editor.org/rfc/rfc9110", "rfc-editor.org"),
        ("https://www.w3.org/TR/html", "w3.org"),
        ("https://vendor.test/docs/api", "documentation path (/docs)"),
        ("https://vendor.test/products/datasheet/x", "documentation path (/datasheet)"),
        ("https://vendor.test/reference/registers", "documentation path (/reference)"),
        ("https://vendor.test/datasheets/part.pdf", "documentation path (/datasheets)"),
        ("https://arxiv.org/pdf/2401.00001.pdf", "arxiv.org"),
    ],
)
def test_ev03_primary_sources_explain_rule(url: str, fragment: str) -> None:
    a = _assess(url)
    assert a.kind == SourceKind.PRIMARY
    assert a.trust_reason.startswith("primary: ")
    assert fragment in a.trust_reason


@pytest.mark.parametrize(
    "url,doc",
    [
        ("https://attacker.example/files/report.pdf", None),
        ("https://attacker.example/download?id=1", _doc(ExtractionMethod.PDF)),
    ],
)
def test_ev03_pdf_alone_is_not_primary(url: str, doc: ExtractedDocument | None) -> None:
    # Anyone can host a PDF: without a primary domain or documentation path it stays UNKNOWN.
    a = _assess(url, doc=doc)
    assert a.kind == SourceKind.UNKNOWN
    assert a.trust_reason.startswith("unknown: PDF document on attacker.example")


def test_ev03_pdf_on_blog_path_is_secondary() -> None:
    assert _assess("https://vendor.test/blog/launch.pdf").kind == SourceKind.SECONDARY


@pytest.mark.parametrize(
    "url,fragment",
    [
        ("https://medium.com/@x/post", "medium.com"),
        ("https://someone.substack.com/p/x", "substack.com"),
        ("https://www.reddit.com/r/esp32", "reddit.com"),
        ("https://electronics.stackexchange.com/q/1", "stackexchange.com"),
        ("https://en.wikipedia.org/wiki/ESP32", "wikipedia.org"),
        ("https://vendor.test/blog/launch", "blog/news path (/blog/)"),
        ("https://blog.vendor.test/launch", "blog/news subdomain"),
    ],
)
def test_ev03_secondary_sources(url: str, fragment: str) -> None:
    a = _assess(url)
    assert a.kind == SourceKind.SECONDARY
    assert fragment in a.trust_reason


def test_ev03_unknown_when_no_rule_matches() -> None:
    a = _assess("https://shop.example.com/item/42")
    assert a.kind == SourceKind.UNKNOWN
    assert "no primary or secondary pattern matched" in a.trust_reason


def test_ev03_not_fooled_by_lookalike_domains() -> None:
    assert _assess("https://notarxiv.org/x").kind == SourceKind.UNKNOWN
    assert _assess("https://arxiv.org.evil.test/x").kind == SourceKind.UNKNOWN
    assert _assess("https://gov.evil.test/x").kind == SourceKind.UNKNOWN


def test_ev03_final_url_is_classified_and_redirect_noted() -> None:
    a = _assess("https://t.co/abc", final_url="https://arxiv.org/abs/1")
    assert a.kind == SourceKind.PRIMARY
    assert "redirected from t.co" in a.trust_reason


def test_ev03_user_preference_mentioned() -> None:
    a = _assess("https://docs.espressif.com/x", prefs=["https://www.espressif.com/en"])
    assert "matches user source preference (espressif.com)" in a.trust_reason
    assert "user source preference" not in _assess("https://other.test/x").trust_reason


def test_preference_parsing() -> None:
    assert preference_domain("espressif.com") == "espressif.com"
    assert preference_domain("https://www.ST.com/en/") == "st.com"
    assert preference_domain("official docs only") is None
    assert preference_domain("datasheets") is None
    assert matching_preference("https://evilst.com/x", ["st.com"]) is None
    assert matching_preference("https://www.st.com/x", ["st.com"]) == "st.com"


def test_ev03_snippet_only_assessment_says_so() -> None:
    assert "search result only" in _assess("https://x.test/a").trust_reason
    assert "search result only" not in _assess("https://x.test/a", doc=_doc()).trust_reason


def test_ev03_trust_reason_capped_at_500_chars() -> None:
    long_host = ".".join(["a" * 60] * 4) + ".test"
    a = _assess(f"https://{long_host}/x", final_url=f"https://{long_host}.gov.uk/y")
    assert len(a.trust_reason) <= 500


# ------------------------------------------------------------------------------ dates


def test_ev03_date_from_page_metadata_wins() -> None:
    page_date = datetime(2025, 5, 1, tzinfo=UTC)
    a = _assess(
        "https://x.test/a",
        doc=_doc(published_at=page_date),
        hit=_hit("https://x.test/a", datetime(2024, 1, 1, tzinfo=UTC)),
    )
    assert a.published_at == page_date and a.date_reason == "from page metadata"


def test_ev03_date_from_search_provider() -> None:
    d = datetime(2026, 1, 1, tzinfo=UTC)
    a = _assess("https://x.test/a", doc=_doc(), hit=_hit("https://x.test/a", d))
    assert a.published_at == d and a.date_reason == "from search provider"


def test_ev03_missing_date_stays_unknown() -> None:
    a = _assess("https://x.test/a", doc=_doc())
    assert a.published_at is None
    assert a.date_reason == "unknown: no date in page metadata or search result"


def test_ev03_old_source_flagged_for_currency() -> None:
    a = _assess("https://x.test/a", doc=_doc(published_at=datetime(2020, 1, 1, tzinfo=UTC)))
    assert a.date_reason == "from page metadata; older than 3 years; check currency"
    recent = _assess("https://x.test/a", doc=_doc(published_at=datetime(2024, 6, 1)))  # naive
    assert "older" not in recent.date_reason


# ------------------------------------------------------------------- same-site check


@pytest.mark.parametrize(
    "host,expected",
    [
        ("arxiv.org", "arxiv.org"),
        ("export.arxiv.org", "arxiv.org"),
        ("a.b.example.com", "example.com"),
        ("www.bbc.co.uk", "bbc.co.uk"),
        ("ox.ac.uk", "ox.ac.uk"),
        ("cs.ox.ac.uk", "ox.ac.uk"),
        ("shop.example.com.tr", "example.com.tr"),
        ("co.uk", "co.uk"),
        ("example.museum.xyz", "museum.xyz"),  # long TLD: two labels
        ("10.0.0.1", "10.0.0.1"),
        ("::1", "::1"),
        ("Example.COM.", "example.com"),
    ],
)
def test_ev01_registrable_domain_approximation(host: str, expected: str) -> None:
    assert registrable_domain(host) == expected


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("https://arxiv.org/abs/1", "https://www.arxiv.org/abs/1", True),
        ("https://export.arxiv.org/abs/1", "https://arxiv.org/abs/1", True),
        ("https://news.bbc.co.uk/x", "https://www.bbc.co.uk/y", True),
        ("https://evil.example/x", "https://arxiv.org/abs/1", False),
        ("https://arxiv.org.evil.example/x", "https://arxiv.org/abs/1", False),
        ("https://evil.co.uk/x", "https://bbc.co.uk/y", False),
        ("https://evil.co.uk/x", "https://co.uk/y", False),
        ("http://10.0.0.1/x", "http://10.0.0.2/x", False),
        ("https://x.example/a", "not a url", False),
        ("https://x.example/a", "http://[::1/", False),
    ],
)
def test_ev01_same_site(a: str, b: str, expected: bool) -> None:
    assert same_site(a, b) is expected
    assert same_site(b, a) is expected
