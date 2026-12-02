"""URL helpers used for source dedup (EV-01) and input hygiene. Pure functions, no network."""

import hashlib
import re
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_PARAMS = frozenset(
    {"gclid", "fbclid", "msclkid", "mc_cid", "mc_eid", "igshid", "ref_src", "_hsenc", "_hsmi"}
)
_DEFAULT_PORTS = {"http": 80, "https": 443}
_WS = re.compile(r"\s+")
_CONTROL_OR_SPACE = re.compile(r"[\x00-\x20\x7f]")
_UNSAFE_TOKEN_CHARS = re.compile(r"[^a-z0-9/+.-]")

MAX_URL_LENGTH = 2048


class InvalidURL(ValueError):
    """The URL cannot be parsed (bad or out-of-range port, broken IPv6 literal, ...).
    The message never contains the URL itself."""


def _split(url: str) -> tuple[SplitResult, str, int | None]:
    """urlsplit + hostname + port, with every parse failure turned into `InvalidURL`."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port  # raises ValueError for "x:abc" / "x:99999"
    except ValueError as exc:
        raise InvalidURL("URL could not be parsed") from exc
    return parts, host, port


def is_valid_http_url(url: object) -> bool:
    """True for a parseable absolute http(s) URL with a host, a valid port (if any), no
    whitespace/control characters and at most `MAX_URL_LENGTH` characters.

    This is input hygiene for search hits, not a safety check: `safe_fetch` still applies the
    SSRF policy to every URL that passes here."""
    if not isinstance(url, str):
        return False
    url = url.strip()
    if not url or len(url) > MAX_URL_LENGTH or _CONTROL_OR_SPACE.search(url):
        return False
    try:
        parts, host, _port = _split(url)
    except InvalidURL:
        return False
    return parts.scheme.lower() in _DEFAULT_PORTS and bool(host)


def normalize_url(url: str) -> str:
    """Canonical form for dedup: lower-case scheme and host, no default port, no fragment,
    no tracking parameters, sorted query, no trailing slash except the root path.

    Raises `InvalidURL` when the URL cannot be parsed. It does not decide whether a URL is safe
    to fetch; that is `safe_fetch`'s job.
    """
    parts, host, port = _split(url)
    scheme = parts.scheme.lower()
    if host.startswith("www."):
        host = host[4:]
    if ":" in host:  # IPv6 literal keeps its brackets
        host = f"[{host}]"
    netloc = host if port is None or _DEFAULT_PORTS.get(scheme) == port else f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"
    query = urlencode(
        sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        )
    )
    return urlunsplit((scheme, netloc, path, query, ""))


def domain_of(url: str) -> str:
    """Lower-case host without `www.`; "" when the URL cannot be parsed."""
    try:
        _parts, host, _port = _split(url)
    except InvalidURL:
        return ""
    return host[4:] if host.startswith("www.") else host


def text_hash(text: str) -> str:
    """sha256 of whitespace-collapsed text; used for passage and content hashes."""
    return hashlib.sha256(_WS.sub(" ", text).strip().encode("utf-8")).hexdigest()


def safe_token(value: object, limit: int = 60) -> str:
    """Reduce a server- or page-controlled value (header, scheme, parser detail) to
    `[a-z0-9/+.-]`, at most `limit` characters, before it goes into an error message."""
    cleaned = _UNSAFE_TOKEN_CHARS.sub("", str(value).lower())[:limit]
    return cleaned or "(none)"
