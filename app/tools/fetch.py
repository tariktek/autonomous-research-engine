"""`safe_fetch`: the only way an agent reaches an arbitrary URL (SEC-01, SEC-04, OR-03).

Every hop (the first request and each redirect) goes through the same checks:

1. URL policy: http/https only, no userinfo, non-empty host, port 80/443 only, no internal
   host names (localhost, *.internal, *.local, metadata names).
2. Address policy: IP literals in any form (decimal, hex, octal, short, IPv6, mapped) are parsed
   by us; host names are resolved once and **every** answer must be publicly routable.
3. DNS rebinding: the request is sent to the validated IP itself (URL host rewritten to the IP,
   `Host` header kept, TLS SNI + certificate verification pinned to the original host name
   through httpcore's `sni_hostname` request extension). The name is never resolved again by
   the HTTP stack, so a second, different DNS answer can never be used.
4. Limits: total wall-clock deadline for the whole fetch, at most `max_redirects` redirects
   followed manually (never https -> http), Content-Length and streamed body capped at
   `max_bytes`, content type allow-list. 429 / 5xx / timeouts are retried by `with_retry`;
   other 4xx are permanent.
5. No content decoding: we ask for `identity`, refuse any other `Content-Encoding` before the
   body is read and read raw bytes, so the size cap is the memory bound (no decompression bomb).

Error messages only contain fixed text or values passed through `safe_token`; nothing a server
controls (headers, Location, body) is echoed verbatim.

Each hop uses a fresh `httpx.AsyncClient` (no cookie jar, no connection reuse across host names,
`trust_env=False` so no proxy or netrc from the environment). Nothing fetched is executed.
"""

import asyncio
import ipaddress
import logging
import re
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

import httpx

from app.schemas.evidence import FetchResult
from app.tools.ports import ToolBlocked, ToolPermanent, ToolTransient
from app.tools.retry import (
    RetryableHTTP,
    RetryPolicy,
    is_retryable_status,
    parse_retry_after,
    with_retry,
)
from app.tools.urls import safe_token

if TYPE_CHECKING:
    from app.config import Settings

log = logging.getLogger(__name__)

USER_AGENT = "autonomous-research-engine/0.1 (research bot)"
ACCEPT = "text/html,application/xhtml+xml,application/pdf;q=0.9,text/plain;q=0.8"
DEFAULT_CONTENT_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "text/plain", "application/pdf"}
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str, int], Awaitable[list[str]]]

# ------------------------------------------------------------------ address policy

_METADATA_IPS: frozenset[IPAddress] = frozenset(
    {
        ipaddress.IPv4Address("169.254.169.254"),  # AWS / GCP / Azure / OpenStack
        ipaddress.IPv4Address("169.254.170.2"),  # AWS ECS task metadata
        ipaddress.IPv4Address("100.100.100.200"),  # Alibaba Cloud
        ipaddress.IPv6Address("fd00:ec2::254"),  # AWS IMDS over IPv6
    }
)
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.IPv6Network("64:ff9b:1::/48")
_CGNAT = ipaddress.IPv4Network("100.64.0.0/10")

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "instance-data",
    }
)
_BLOCKED_SUFFIXES = (".localhost", ".internal", ".local", ".localdomain", ".home.arpa")
_NUMERIC_PART = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")


def parse_ip_literal(host: str) -> IPAddress | None:
    """Parse `host` as an IP literal the way `inet_aton` / browsers do, so `2130706433`,
    `0x7f000001`, `0177.0.0.1` and `127.1` all become 127.0.0.1. Returns None for names."""
    h = host.strip().strip("[]").lower()
    if ":" in h:
        try:
            return ipaddress.IPv6Address(h.split("%", 1)[0])
        except ValueError:
            return None
    parts = h.split(".")
    if not 1 <= len(parts) <= 4 or not all(_NUMERIC_PART.match(p) for p in parts):
        return None
    values: list[int] = []
    for p in parts:
        if p.startswith("0x"):
            values.append(int(p[2:] or "0", 16))
        elif len(p) > 1 and p.startswith("0"):
            try:
                values.append(int(p, 8))
            except ValueError:
                return None
        else:
            values.append(int(p, 10))
    *head, last = values
    if any(v > 255 for v in head) or last >= 256 ** (4 - len(head)):
        return None
    addr = last
    for i, v in enumerate(head):
        addr += v << (8 * (3 - i))
    return ipaddress.IPv4Address(addr)


def _looks_numeric(host: str) -> bool:
    """A host whose last label is numeric is meant as an IP; if we cannot parse it, refuse it
    rather than let the system resolver interpret it differently."""
    last = host.rsplit(".", 1)[-1]
    return bool(_NUMERIC_PART.match(last))


def is_public_ip(ip: IPAddress) -> bool:
    """True only for globally routable unicast addresses that are not cloud metadata."""
    if ip in _METADATA_IPS:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:  # ::ffff:a.b.c.d
            return is_public_ip(ip.ipv4_mapped)
        if int(ip) >> 32 == 0:  # ::, ::1 and deprecated IPv4-compatible ::a.b.c.d
            return False
        if ip in _NAT64:  # 64:ff9b::a.b.c.d reaches the embedded IPv4 address
            return is_public_ip(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip in _NAT64_LOCAL or ip.sixtofour is not None or ip.teredo is not None:
            return False  # tunnelling forms: refuse outright
        if ip.is_site_local:
            return False
    elif ip in _CGNAT or ip == ipaddress.IPv4Address("255.255.255.255"):
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def blocked_hostname(host: str) -> bool:
    h = host.lower().rstrip(".")
    return h in _BLOCKED_HOSTNAMES or h.endswith(_BLOCKED_SUFFIXES)


async def system_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


# ------------------------------------------------------------------ policy objects


@dataclass(frozen=True)
class FetchPolicy:
    max_bytes: int = 10 * 1024 * 1024
    timeout_seconds: float = 20.0
    max_redirects: int = 3
    allowed_ports: frozenset[int] = frozenset({80, 443})
    allowed_content_types: frozenset[str] = DEFAULT_CONTENT_TYPES
    user_agent: str = USER_AGENT

    @classmethod
    def from_settings(cls, settings: "Settings") -> "FetchPolicy":
        return cls(
            max_bytes=settings.fetch_max_bytes,
            timeout_seconds=settings.fetch_timeout_seconds,
            max_redirects=settings.fetch_max_redirects,
        )


@dataclass(frozen=True)
class _Target:
    url: httpx.URL  # as requested, with the host name
    host: str  # ASCII (IDNA) host name or IP literal, no trailing dot
    port: int
    ip: IPAddress  # validated address the request is pinned to
    is_ip_literal: bool

    def pinned_url(self) -> httpx.URL:
        return self.url.copy_with(host=str(self.ip))

    def host_header(self) -> str:
        default = 443 if self.url.scheme == "https" else 80
        host = f"[{self.host}]" if ":" in self.host else self.host
        return host if self.port == default else f"{host}:{self.port}"


@dataclass
class _Hop:
    target: _Target
    status: int
    location: str | None = None
    content_type: str = ""
    body: bytes = b""


class NonClosingTransport(httpx.AsyncBaseTransport):
    """Lets an injected transport (tests) outlive the per-hop clients."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        if isinstance(response.stream, httpx.ByteStream):
            # An in-memory response (httpx.MockTransport) is pre-read and decoded by httpx;
            # hand on an unread copy over the original bytes so the caller sees what a network
            # response would give it (raw, undecoded, streamable).
            return httpx.Response(
                response.status_code,
                headers=response.headers,
                stream=response.stream,
                extensions=response.extensions,
            )
        return response

    async def aclose(self) -> None:
        return None


def media_type(header: str | None) -> str:
    return (header or "").split(";", 1)[0].strip().lower()


def is_identity_encoding(header: str | None) -> bool:
    """True when `Content-Encoding` is absent or only says `identity`."""
    return all(token.strip().lower() in ("", "identity") for token in (header or "").split(","))


# ------------------------------------------------------------------------ fetcher


class SafeFetcher:
    """`Fetcher` implementation with SSRF, size, time and redirect limits."""

    def __init__(
        self,
        policy: FetchPolicy | None = None,
        retry: RetryPolicy | None = None,
        *,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        self.policy = policy or FetchPolicy()
        self.retry = retry or RetryPolicy()
        self._resolver = resolver or system_resolver
        self._transport = NonClosingTransport(transport) if transport is not None else None
        self._sleep = sleep

    @classmethod
    def from_settings(
        cls,
        settings: "Settings",
        *,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> "SafeFetcher":
        return cls(
            FetchPolicy.from_settings(settings),
            RetryPolicy.from_settings(settings),
            resolver=resolver,
            transport=transport,
        )

    async def fetch(self, url: str, *, trace_id: UUID) -> FetchResult:
        started = time.monotonic()
        try:
            async with asyncio.timeout(self.policy.timeout_seconds):
                hop, redirects = await self._follow(url, trace_id)
        except TimeoutError as exc:
            raise ToolTransient(
                "deadline_exceeded",
                f"fetch exceeded {self.policy.timeout_seconds:g}s",
            ) from exc
        elapsed_ms = int((time.monotonic() - started) * 1000)
        log.info(
            "fetched %s",
            hop.target.host,
            extra={"trace_id": trace_id, "status": hop.status, "duration_ms": elapsed_ms},
        )
        return FetchResult(
            requested_url=url,
            final_url=str(hop.target.url),
            status_code=hop.status,
            content_type=hop.content_type,
            body=hop.body,
            redirects=redirects,
            retrieved_at=datetime.now(UTC),
            elapsed_ms=elapsed_ms,
        )

    async def _follow(self, url: str, trace_id: UUID) -> tuple[_Hop, list[str]]:
        redirects: list[str] = []
        current = url
        while True:
            hop = await with_retry(
                partial(self._hop, current),
                self.retry,
                what="fetch",
                trace_id=trace_id,
                sleep=self._sleep,
            )
            if hop.location is None:
                return hop, redirects
            if len(redirects) >= self.policy.max_redirects:
                raise ToolBlocked(
                    "too_many_redirects", f"more than {self.policy.max_redirects} redirects"
                )
            try:
                next_url = hop.target.url.join(hop.location)
            except (httpx.InvalidURL, TypeError, ValueError) as exc:
                raise ToolBlocked("bad_url", "redirect Location could not be parsed") from exc
            if hop.target.url.scheme == "https" and next_url.scheme != "https":
                raise ToolBlocked("insecure_redirect", "redirect from https to a non-https URL")
            current = str(next_url)
            redirects.append(current)

    async def _validate(self, url: str) -> _Target:
        try:
            parsed = httpx.URL(url)
        except (httpx.InvalidURL, TypeError, ValueError) as exc:
            raise ToolBlocked("bad_url", "URL could not be parsed") from exc
        if parsed.scheme not in ("http", "https"):
            raise ToolBlocked("scheme", f"scheme {safe_token(parsed.scheme)} is not allowed")
        if parsed.userinfo:
            raise ToolBlocked("userinfo", "credentials in URLs are not allowed")
        try:
            host = parsed.raw_host.decode("ascii").lower().rstrip(".")
        except UnicodeDecodeError as exc:
            raise ToolBlocked("bad_host", "host is not valid ASCII/IDNA") from exc
        if not host:
            raise ToolBlocked("bad_host", "URL has no host")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port not in self.policy.allowed_ports:
            raise ToolBlocked("port", f"port {port} is not allowed")

        literal = parse_ip_literal(host)
        if literal is not None:
            addresses: list[IPAddress] = [literal]
        else:
            if ":" in host or _looks_numeric(host):
                raise ToolBlocked("bad_host", "malformed IP literal")
            if blocked_hostname(host):
                raise ToolBlocked("ssrf_blocked", "internal host name")
            try:
                answers = await self._resolver(host, port)
            except (OSError, UnicodeError) as exc:
                raise ToolPermanent("dns_error", "host name could not be resolved") from exc
            if not answers:
                raise ToolPermanent("dns_error", "host name has no addresses")
            addresses = []
            for answer in answers:
                ip = parse_ip_literal(answer)
                if ip is None:
                    raise ToolBlocked("ssrf_blocked", "resolver returned a non-IP answer")
                addresses.append(ip)

        if not all(is_public_ip(ip) for ip in addresses):
            raise ToolBlocked("ssrf_blocked", "target address is not publicly routable")
        pinned = addresses[0]
        if isinstance(pinned, ipaddress.IPv6Address) and pinned.ipv4_mapped is not None:
            pinned = pinned.ipv4_mapped
        return _Target(
            url=parsed.copy_with(fragment=None),
            host=host,
            port=port,
            ip=pinned,
            is_ip_literal=literal is not None,
        )

    async def _hop(self, url: str) -> _Hop:
        target = await self._validate(url)
        headers = {
            "Host": target.host_header(),
            "User-Agent": self.policy.user_agent,
            "Accept": ACCEPT,
            # No compression: the size cap then applies to what we hold in memory, and a
            # small compressed chunk cannot inflate into a huge one (decompression bomb).
            "Accept-Encoding": "identity",
        }
        extensions: dict[str, object] = {}
        if target.url.scheme == "https" and not target.is_ip_literal:
            # TLS SNI and certificate hostname check use the name, the socket uses the IP.
            extensions["sni_hostname"] = target.host
        timeout = httpx.Timeout(self.policy.timeout_seconds)
        async with httpx.AsyncClient(
            transport=self._transport,
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
        ) as client:
            request = client.build_request(
                "GET", target.pinned_url(), headers=headers, extensions=extensions
            )
            try:
                response = await client.send(request, stream=True)
            except httpx.TimeoutException:
                raise  # retried by with_retry
            except (httpx.HTTPError, httpx.StreamError, httpx.InvalidURL) as exc:
                raise ToolPermanent("network_error", type(exc).__name__) from exc
            try:
                return await self._read(target, response)
            except httpx.TimeoutException:
                raise
            except (httpx.HTTPError, httpx.StreamError, httpx.InvalidURL) as exc:
                # TransportError, DecodingError (a RequestError), protocol errors, ...: nothing
                # from httpx escapes as an unexpected exception.
                raise ToolPermanent("network_error", type(exc).__name__) from exc
            finally:
                await response.aclose()

    async def _read(self, target: _Target, response: httpx.Response) -> _Hop:
        status = response.status_code
        if status in _REDIRECT_STATUSES:
            location = response.headers.get("location")
            if not location:
                raise ToolPermanent("redirect_without_location", f"http {status} without Location")
            return _Hop(target=target, status=status, location=location.strip())
        if is_retryable_status(status):
            raise RetryableHTTP(status, parse_retry_after(response.headers.get("retry-after")))
        if not 200 <= status < 300:
            raise ToolPermanent(f"http_{status}", f"server answered {status}")

        ctype = media_type(response.headers.get("content-type"))
        if ctype not in self.policy.allowed_content_types:
            raise ToolBlocked("content_type", f"content type {safe_token(ctype)} not allowed")
        if not is_identity_encoding(response.headers.get("content-encoding")):
            # We asked for identity; a server that compresses anyway could inflate a few KB into
            # gigabytes (gzip/deflate/br/zstd, stacked). Refuse before touching the body.
            raise ToolBlocked("content_encoding", "compressed response refused")

        limit = self.policy.max_bytes
        declared = response.headers.get("content-length")
        if declared is not None and declared.strip().isdigit() and int(declared) > limit:
            raise ToolBlocked("too_large", f"Content-Length over {limit} bytes")
        chunks: list[bytes] = []
        size = 0
        # aiter_raw: bytes exactly as received (after chunked framing), never decompressed.
        async for chunk in response.aiter_raw():
            size += len(chunk)
            if size > limit:
                raise ToolBlocked("too_large", f"body over {limit} bytes")
            chunks.append(chunk)
        return _Hop(target=target, status=status, content_type=ctype, body=b"".join(chunks))
