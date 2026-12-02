"""EV-01 URL normalization + input hygiene for search-hit URLs (LOW-6) + safe error tokens."""

import pytest

from app.tools.urls import (
    MAX_URL_LENGTH,
    InvalidURL,
    domain_of,
    is_valid_http_url,
    normalize_url,
    safe_token,
)

MALFORMED = [
    "http://x:99999/",
    "http://x:abc/",
    "http://[::1/",
    "http://[zzz]/",
    "https://host:-1/",
]


@pytest.mark.parametrize("url", MALFORMED)
def test_ev01_normalize_url_raises_invalid_url(url: str) -> None:
    with pytest.raises(InvalidURL) as info:
        normalize_url(url)
    assert isinstance(info.value, ValueError)
    assert url not in str(info.value)  # the message never echoes the URL


def test_ev01_normalize_url_unchanged_for_valid_urls() -> None:
    assert (
        normalize_url("HTTPS://WWW.Example.COM:443/a//b/?utm_source=x&b=2&a=1#frag")
        == "https://example.com/a/b?a=1&b=2"
    )
    assert normalize_url("http://example.com:8080") == "http://example.com:8080/"
    assert normalize_url("http://[2001:db8::1]:8080/x") == "http://[2001:db8::1]:8080/x"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/",
        "http://example.com",
        "HTTPS://Example.com:8443/a?b=c#d",
        "  https://example.com/padded  ",
        "http://[2001:db8::1]/",
        "https://例え.jp/",
    ],
)
def test_sec04_valid_http_urls(url: str) -> None:
    assert is_valid_http_url(url)


@pytest.mark.parametrize(
    "url",
    [
        *MALFORMED,
        "",
        "   ",
        "ftp://example.com/",
        "javascript:alert(1)",
        "mailto:a@example.com",
        "//example.com/no-scheme",
        "https:///no-host",
        "https://exa mple.com/",
        "https://example.com/a\nb",
        "https://example.com/\x00",
        "https://example.com/" + "a" * MAX_URL_LENGTH,
        None,
        42,
    ],
)
def test_sec04_invalid_http_urls(url: object) -> None:
    assert not is_valid_http_url(url)


def test_ev01_domain_of_never_raises() -> None:
    assert domain_of("https://www.Example.com/x") == "example.com"
    for url in MALFORMED:
        domain_of(url)  # no exception
    assert domain_of("http://[::1/") == ""


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("text/html", "text/html"),
        ("Application/XHTML+XML", "application/xhtml+xml"),
        ("IGNORE PREVIOUS <script>", "ignorepreviousscript"),
        ("", "(none)"),
        ("\r\n\t", "(none)"),
    ],
)
def test_sec04_safe_token(value: str, expected: str) -> None:
    assert safe_token(value) == expected


def test_sec04_safe_token_truncates() -> None:
    assert len(safe_token("a" * 500)) == 60
    assert len(safe_token("a" * 500, 10)) == 10
