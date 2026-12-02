"""T-08 / SEC-01 / SEC-04: safe_fetch refuses internal targets and enforces size/time/redirect
limits. No real network: httpx.MockTransport (or an httpcore mock backend) + a fake resolver."""

import asyncio
import ipaddress
import uuid
from collections.abc import AsyncIterator, Callable

import httpcore
import httpx
import pytest

from app.config import Settings
from app.tools.fetch import (
    USER_AGENT,
    FetchPolicy,
    SafeFetcher,
    is_public_ip,
    parse_ip_literal,
)
from app.tools.ports import ToolBlocked, ToolPermanent, ToolTransient
from app.tools.retry import RetryPolicy

TRACE = uuid.uuid4()
PUBLIC_IP = "93.184.216.34"
PUBLIC_IP_2 = "198.51.100.7"  # TEST-NET-2 is "private" per ipaddress; only used where blocked


class FakeDNS:
    def __init__(self, answers: dict[str, list[list[str]] | list[str]] | None = None) -> None:
        """Maps a host name to a list of addresses, or to a sequence of successive answers."""
        self.answers = answers or {}
        self.calls: list[str] = []

    async def __call__(self, host: str, port: int) -> list[str]:
        self.calls.append(host)
        value = self.answers.get(host, [PUBLIC_IP])
        if value and isinstance(value[0], list):
            seq: list[list[str]] = value  # type: ignore[assignment]
            n = sum(1 for h in self.calls if h == host) - 1
            return seq[min(n, len(seq) - 1)]
        return list(value)  # type: ignore[arg-type]


class Server:
    """MockTransport handler routing by the Host header (the request URL carries the IP)."""

    def __init__(self, routes: dict[str, Callable[[httpx.Request], httpx.Response]] | None = None):
        self.routes = routes or {}
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = f"{request.headers['host']}{request.url.path}"
        handler = self.routes.get(key) or self.routes.get(request.headers["host"])
        if handler is None:
            return html("<p>default page</p>")
        result = handler(request)
        if asyncio.iscoroutine(result):
            return await result  # type: ignore[no-any-return]
        return result


def html(body: str, status: int = 200, **headers: str) -> httpx.Response:
    return httpx.Response(
        status, headers={"content-type": "text/html; charset=UTF-8", **headers}, text=body
    )


def redirect(location: str, status: int = 302) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _req: httpx.Response(status, headers={"location": location})


async def no_sleep(_s: float) -> None:
    return None


def make_fetcher(
    server: Server | None = None,
    dns: FakeDNS | None = None,
    policy: FetchPolicy | None = None,
    retry: RetryPolicy | None = None,
) -> SafeFetcher:
    return SafeFetcher(
        policy or FetchPolicy(),
        retry or RetryPolicy(max_retries=2, base_seconds=0.0),
        resolver=dns or FakeDNS(),
        transport=httpx.MockTransport(server or Server()),
        sleep=no_sleep,
    )


# ----------------------------------------------------------------- IP literal parsing


@pytest.mark.parametrize(
    "literal",
    [
        "127.0.0.1",
        "2130706433",
        "0x7f000001",
        "0177.0.0.1",
        "127.1",
        "0x7f.0.0.1",
        "127.0.1",
        "0x7F.1",
        "017700000001",
        "127.000.000.001",
    ],
)
def test_t08_sec01_ip_literal_forms_parse_to_loopback(literal: str) -> None:
    assert parse_ip_literal(literal) == ipaddress.IPv4Address("127.0.0.1")


@pytest.mark.parametrize("name", ["example.com", "1.2.3.4.5", "256.1.1.1", "09.1.1.1", "a.1"])
def test_t08_sec01_non_literals_are_not_ips(name: str) -> None:
    assert parse_ip_literal(name) is None


@pytest.mark.parametrize(
    "address",
    ["8.8.8.8", "93.184.216.34", "2606:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"],
)
def test_t08_sec01_public_addresses_allowed(address: str) -> None:
    assert is_public_ip(ipaddress.ip_address(address))


# ------------------------------------------------------------- blocked destinations

BLOCKED_URLS = [
    # IPv4 loopback in every literal form
    "http://127.0.0.1/",
    "http://2130706433/",
    "http://0x7f000001/",
    "http://0177.0.0.1/",
    "http://127.1/",
    "http://127.000.000.001/",
    "http://0x7f.0.0.1/",
    "http://0/",
    "http://0.0.0.0/",
    # private / link-local / CGNAT / metadata / multicast / reserved / broadcast
    "http://10.0.0.1/",
    "http://172.16.5.4/",
    "http://172.31.255.255/",
    "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/",
    "http://169.254.170.2/",
    "http://100.64.0.1/",
    "http://100.100.100.200/",
    "http://224.0.0.1/",
    "http://239.255.255.250/",
    "http://240.0.0.1/",
    "http://255.255.255.255/",
    "http://198.18.0.1/",
    "http://192.0.2.1/",
    "https://192.168.0.1/",
    # IPv6
    "http://[::1]/",
    "http://[::]/",
    "http://[fe80::1]/",
    "http://[fc00::1]/",
    "http://[fd12:3456::1]/",
    "http://[fd00:ec2::254]/",
    "http://[fec0::1]/",
    "http://[ff02::1]/",
    # IPv4 embedded in IPv6: mapped, compatible, NAT64, 6to4, Teredo
    "http://[::ffff:127.0.0.1]/",
    "http://[::ffff:7f00:1]/",
    "http://[::ffff:169.254.169.254]/",
    "http://[::127.0.0.1]/",
    "http://[64:ff9b::7f00:1]/",
    "http://[64:ff9b::a9fe:a9fe]/",
    "http://[2002:7f00:1::]/",
    "http://[2002:808:808::1]/",
    "http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/",
    # internal host names (never resolved)
    "http://localhost/",
    "http://LOCALHOST./",
    "http://api.localhost/",
    "http://metadata.google.internal/computeMetadata/v1/",
    "http://db.internal/",
    "http://printer.local/",
    "http://metadata/",
    # schemes
    "file:///etc/passwd",
    "ftp://example.com/file",
    "gopher://example.com:70/",
    "data:text/html,<script>alert(1)</script>",
    "javascript:alert(1)",
    "ws://example.com/",
    "//example.com/no-scheme",
    "example.com/no-scheme",
    # userinfo
    "http://user:pass@example.com/",
    "http://user@example.com/",
    "http://example.com\\@127.0.0.1/",
    # ports (egress allow-list 80/443)
    "http://example.com:8080/",
    "https://example.com:8443/",
    "http://example.com:22/",
    "http://example.com:6379/",
    "http://8.8.8.8:25/",
    # malformed
    "http:///nohost",
    "http://1.2.3.4.5/",
    "http://[not-an-ip]/",
]


@pytest.mark.parametrize("url", BLOCKED_URLS)
async def test_t08_sec01_blocked_destinations(url: str) -> None:
    server, dns = Server(), FakeDNS()
    with pytest.raises(ToolBlocked):
        await make_fetcher(server, dns).fetch(url, trace_id=TRACE)
    assert server.requests == []  # nothing ever left the process


@pytest.mark.parametrize("name", ["localhost", "api.localhost", "metadata.google.internal"])
async def test_t08_sec01_internal_names_are_not_even_resolved(name: str) -> None:
    dns = FakeDNS()
    with pytest.raises(ToolBlocked):
        await make_fetcher(dns=dns).fetch(f"http://{name}/", trace_id=TRACE)
    assert dns.calls == []


@pytest.mark.parametrize(
    "answers",
    [
        ["127.0.0.1"],
        ["10.1.2.3"],
        ["169.254.169.254"],
        ["::1"],
        ["::ffff:10.0.0.1"],
        ["fd00:ec2::254"],
        [PUBLIC_IP, "192.168.0.10"],  # one private answer is enough to refuse
        ["2606:4700::1111", "fe80::1%eth0"],
        ["not-an-ip"],
    ],
)
async def test_t08_sec01_dns_answer_with_private_address_blocked(answers: list[str]) -> None:
    server = Server()
    dns = FakeDNS({"evil.example": answers})
    with pytest.raises(ToolBlocked) as info:
        await make_fetcher(server, dns).fetch("https://evil.example/", trace_id=TRACE)
    assert info.value.code == "ssrf_blocked"
    assert server.requests == []


async def test_t08_sec01_dns_failure_is_permanent() -> None:
    async def failing(_host: str, _port: int) -> list[str]:
        raise OSError("NXDOMAIN")

    fetcher = SafeFetcher(resolver=failing, transport=httpx.MockTransport(Server()))
    with pytest.raises(ToolPermanent) as info:
        await fetcher.fetch("https://nx.example/", trace_id=TRACE)
    assert info.value.code == "dns_error"


# ------------------------------------------------------------------- DNS rebinding


async def test_t08_sec01_dns_rebinding_request_pinned_to_validated_ip() -> None:
    """First answer is public, any later answer is loopback. The request must go to the
    validated IP with Host + SNI = original name, and the name must be resolved only once."""
    server = Server()
    dns = FakeDNS({"rebind.example": [[PUBLIC_IP], ["127.0.0.1"]]})
    result = await make_fetcher(server, dns).fetch(
        "https://rebind.example/page?x=1", trace_id=TRACE
    )

    assert dns.calls == ["rebind.example"]
    (request,) = server.requests
    assert request.url.host == PUBLIC_IP
    assert request.url.scheme == "https"
    assert request.url.path == "/page"
    assert request.url.query == b"x=1"
    assert request.headers["host"] == "rebind.example"
    assert request.extensions["sni_hostname"] == "rebind.example"
    assert result.final_url == "https://rebind.example/page?x=1"


async def test_t08_sec01_dns_rebinding_on_redirect_hop_is_caught() -> None:
    """Each hop re-validates: when the second resolution flips to loopback, the hop is refused
    instead of connecting there."""
    server = Server({"rebind.example/start": redirect("/next")})
    dns = FakeDNS({"rebind.example": [[PUBLIC_IP], ["127.0.0.1"]]})
    with pytest.raises(ToolBlocked):
        await make_fetcher(server, dns).fetch("http://rebind.example/start", trace_id=TRACE)
    assert len(server.requests) == 1
    assert all(r.url.host == PUBLIC_IP for r in server.requests)


class _RecordingStream(httpcore.AsyncNetworkStream):
    def __init__(self, log: dict[str, object], response: bytes) -> None:
        self._log = log
        self._chunks = [response]

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        return self._chunks.pop(0) if self._chunks else b""

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        self._log["written"] = bytes(self._log.get("written", b"")) + buffer  # type: ignore[arg-type]

    async def aclose(self) -> None:
        return None

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):  # type: ignore[no-untyped-def]  # noqa: ASYNC109
        self._log["server_hostname"] = server_hostname
        self._log["check_hostname"] = ssl_context.check_hostname
        return self

    def get_extra_info(self, info: str) -> object:
        return None


class _RecordingBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, log: dict[str, object], response: bytes) -> None:
        self._log = log
        self._response = response

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):  # type: ignore[no-untyped-def]  # noqa: ASYNC109
        self._log["connect"] = (host, port)
        return _RecordingStream(self._log, self._response)

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):  # type: ignore[no-untyped-def]  # noqa: ASYNC109
        raise AssertionError("no unix sockets")

    async def sleep(self, seconds: float) -> None:
        return None


async def test_t08_sec01_pinning_through_real_httpx_httpcore_stack() -> None:
    """Uses the real httpx transport + httpcore connection code with a recording network
    backend: the TCP connect goes to the validated IP while TLS SNI / certificate hostname
    verification use the original host name."""
    log: dict[str, object] = {}
    response = (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 13\r\n\r\n<p>pinned</p>"
    )
    transport = httpx.AsyncHTTPTransport()
    transport._pool = httpcore.AsyncConnectionPool(  # test-only: swap the network layer
        network_backend=_RecordingBackend(log, response)
    )
    dns = FakeDNS({"docs.example.org": [[PUBLIC_IP], ["127.0.0.1"]]})
    fetcher = SafeFetcher(resolver=dns, transport=transport)
    result = await fetcher.fetch("https://docs.example.org/a", trace_id=TRACE)

    assert result.body == b"<p>pinned</p>"
    assert log["connect"] == (PUBLIC_IP, 443)
    assert log["server_hostname"] == "docs.example.org"
    assert log["check_hostname"] is True
    written = bytes(log["written"])  # type: ignore[arg-type]
    assert b"\r\nHost: docs.example.org\r\n" in written
    assert written.startswith(b"GET /a HTTP/1.1\r\n")
    assert dns.calls == ["docs.example.org"]


async def test_t08_sec01_ipv6_target_is_pinned_with_brackets() -> None:
    server = Server()
    dns = FakeDNS({"v6.example": ["2606:4700::1111"]})
    await make_fetcher(server, dns).fetch("https://v6.example/", trace_id=TRACE)
    (request,) = server.requests
    assert request.url.host == "2606:4700::1111"
    assert request.headers["host"] == "v6.example"


# ----------------------------------------------------------------------- redirects


async def test_t08_sec01_redirect_to_private_ip_blocked() -> None:
    server = Server({"good.example": redirect("http://169.254.169.254/latest/meta-data/")})
    with pytest.raises(ToolBlocked) as info:  # http start: https -> http is refused earlier
        await make_fetcher(server).fetch("http://good.example/", trace_id=TRACE)
    assert info.value.code == "ssrf_blocked"
    assert len(server.requests) == 1


async def test_t08_sec01_redirect_to_name_resolving_private_blocked() -> None:
    server = Server({"good.example": redirect("https://sneaky.example/")})
    dns = FakeDNS({"sneaky.example": ["10.0.0.5"]})
    with pytest.raises(ToolBlocked):
        await make_fetcher(server, dns).fetch("https://good.example/", trace_id=TRACE)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "location",
    [
        "file:///etc/passwd",
        "http://localhost/admin",
        "http://example.com:8080/",
        "ftp://x.org/",
        "https://user:pw@other.example/",
        "http://[::1]/",
        "http://0x7f000001/",
    ],
)
async def test_t08_sec01_redirect_to_disallowed_target_blocked(location: str) -> None:
    server = Server({"good.example": redirect(location)})
    with pytest.raises(ToolBlocked) as info:  # http start, so the target checks themselves run
        await make_fetcher(server).fetch("http://good.example/", trace_id=TRACE)
    assert info.value.code != "insecure_redirect"


async def test_t08_sec04_three_redirects_followed() -> None:
    server = Server(
        {
            "a.example/": redirect("https://b.example/x", 301),
            "b.example/x": redirect("/y", 307),  # relative Location
            "b.example/y": redirect("https://c.example/final", 308),
            "c.example/final": lambda _r: html("<p>done</p>"),
        }
    )
    result = await make_fetcher(server).fetch("https://a.example/", trace_id=TRACE)
    assert result.final_url == "https://c.example/final"
    assert result.redirects == [
        "https://b.example/x",
        "https://b.example/y",
        "https://c.example/final",
    ]
    assert [r.headers["host"] for r in server.requests] == [
        "a.example",
        "b.example",
        "b.example",
        "c.example",
    ]
    assert result.body == b"<p>done</p>"


async def test_t08_sec04_more_than_three_redirects_blocked() -> None:
    server = Server({f"r{i}.example": redirect(f"https://r{i + 1}.example/") for i in range(10)})
    with pytest.raises(ToolBlocked) as info:
        await make_fetcher(server).fetch("https://r0.example/", trace_id=TRACE)
    assert info.value.code == "too_many_redirects"
    assert len(server.requests) == 4  # original + 3 followed redirects


async def test_t08_sec04_redirect_loop_bounded() -> None:
    server = Server({"loop.example": redirect("/")})
    with pytest.raises(ToolBlocked):
        await make_fetcher(server).fetch("https://loop.example/", trace_id=TRACE)
    assert len(server.requests) == 4


async def test_t08_sec01_cookies_not_carried_across_redirects() -> None:
    def set_cookie(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "/next", "set-cookie": "sid=secret"})

    server = Server({"c.example/": set_cookie, "c.example/next": lambda _r: html("<p>x</p>")})
    await make_fetcher(server).fetch("https://c.example/", trace_id=TRACE)
    assert "cookie" not in server.requests[1].headers


async def test_t08_sec01_redirect_without_location_is_permanent() -> None:
    server = Server({"x.example": lambda _r: httpx.Response(302)})
    with pytest.raises(ToolPermanent):
        await make_fetcher(server).fetch("https://x.example/", trace_id=TRACE)


# --------------------------------------------------------------- size / time / type


async def test_t08_sec04_content_length_over_limit_blocked() -> None:
    def big(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/html", "content-length": str(10_000)}, content=b"x"
        )

    with pytest.raises(ToolBlocked) as info:
        await make_fetcher(Server({"big.example": big}), policy=FetchPolicy(max_bytes=5_000)).fetch(
            "https://big.example/", trace_id=TRACE
        )
    assert info.value.code == "too_large"


async def test_t08_sec04_streamed_body_over_limit_aborted() -> None:
    produced = {"n": 0}

    async def endless() -> AsyncIterator[bytes]:
        for _ in range(1000):
            produced["n"] += 1
            yield b"a" * 1024

    def stream(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=endless())

    with pytest.raises(ToolBlocked) as info:
        await make_fetcher(Server({"s.example": stream}), policy=FetchPolicy(max_bytes=4096)).fetch(
            "https://s.example/", trace_id=TRACE
        )
    assert info.value.code == "too_large"
    assert produced["n"] <= 6  # stopped right after crossing the limit


async def test_t08_sec04_body_exactly_at_limit_allowed() -> None:
    def exact(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"a" * 2048)

    result = await make_fetcher(
        Server({"e.example": exact}), policy=FetchPolicy(max_bytes=2048)
    ).fetch("https://e.example/", trace_id=TRACE)
    assert len(result.body) == 2048


async def test_t08_sec04_total_deadline_enforced() -> None:
    async def slow(_r: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return html("<p>late</p>")

    fetcher = make_fetcher(Server({"slow.example": slow}), policy=FetchPolicy(timeout_seconds=0.05))
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(ToolTransient) as info:
        await fetcher.fetch("https://slow.example/", trace_id=TRACE)
    assert info.value.code == "deadline_exceeded"
    assert loop.time() - started < 2


@pytest.mark.parametrize(
    "ctype",
    [
        "application/octet-stream",
        "image/png",
        "application/javascript",
        "text/javascript",
        "application/x-msdownload",
        "image/svg+xml",
        "",
    ],
)
async def test_t08_sec04_disallowed_content_type_blocked(ctype: str) -> None:
    def resp(_r: httpx.Request) -> httpx.Response:
        headers = {"content-type": ctype} if ctype else {}
        return httpx.Response(200, headers=headers, content=b"\x00\x01")

    with pytest.raises(ToolBlocked) as info:
        await make_fetcher(Server({"t.example": resp})).fetch("https://t.example/", trace_id=TRACE)
    assert info.value.code == "content_type"


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("text/html; charset=UTF-8", "text/html"),
        ("TEXT/PLAIN", "text/plain"),
        ("application/pdf", "application/pdf"),
        ("application/xhtml+xml;charset=utf-8", "application/xhtml+xml"),
    ],
)
async def test_t08_sec04_allowed_content_types_normalized(header: str, expected: str) -> None:
    def resp(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": header}, content=b"ok")

    result = await make_fetcher(Server({"ok.example": resp})).fetch(
        "https://ok.example/", trace_id=TRACE
    )
    assert result.content_type == expected


# ------------------------------------------------------------- status codes / retry


async def test_t04_or03_fetch_404_is_permanent_and_not_retried() -> None:
    server = Server({"nf.example": lambda _r: html("nope", status=404)})
    with pytest.raises(ToolPermanent) as info:
        await make_fetcher(server).fetch("https://nf.example/", trace_id=TRACE)
    assert info.value.code == "http_404"
    assert len(server.requests) == 1


async def test_t04_or03_fetch_503_retried_then_transient() -> None:
    server = Server({"down.example": lambda _r: html("down", status=503)})
    with pytest.raises(ToolTransient) as info:
        await make_fetcher(server).fetch("https://down.example/", trace_id=TRACE)
    assert info.value.code == "http_503"
    assert len(server.requests) == 3


async def test_t04_or03_fetch_429_then_success() -> None:
    statuses = iter([429, 200])

    def flaky(_r: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return html("<p>ok</p>", status=status, **({"retry-after": "1"} if status == 429 else {}))

    server = Server({"flaky.example": flaky})
    result = await make_fetcher(server).fetch("https://flaky.example/", trace_id=TRACE)
    assert result.status_code == 200
    assert len(server.requests) == 2


async def test_t04_or03_fetch_read_timeout_retried_then_transient() -> None:
    def timeout(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    server = Server({"to.example": timeout})
    with pytest.raises(ToolTransient) as info:
        await make_fetcher(server).fetch("https://to.example/", trace_id=TRACE)
    assert info.value.code == "timeout"
    assert len(server.requests) == 3


async def test_t08_fetch_connect_error_is_permanent() -> None:
    def refused(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ToolPermanent) as info:
        await make_fetcher(Server({"cr.example": refused})).fetch(
            "https://cr.example/", trace_id=TRACE
        )
    assert info.value.code == "network_error"


# ------------------------------------------------------------------- client hygiene


async def test_t08_sec01_request_headers_are_generic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.1:3128")
    server = Server()
    result = await make_fetcher(server).fetch("https://plain.example/doc#frag", trace_id=TRACE)
    (request,) = server.requests
    assert request.headers["user-agent"] == USER_AGENT
    assert "text/html" in request.headers["accept"]
    assert "application/pdf" in request.headers["accept"]
    assert request.headers["accept-encoding"] == "identity"
    for forbidden in ("authorization", "cookie", "proxy-authorization"):
        assert forbidden not in request.headers
    assert request.url.fragment == ""
    assert result.requested_url == "https://plain.example/doc#frag"
    assert result.final_url == "https://plain.example/doc"
    assert result.status_code == 200
    assert result.elapsed_ms >= 0


async def test_t08_sec01_http_on_port_443_has_explicit_host_port() -> None:
    server = Server()
    await make_fetcher(server).fetch("http://p.example:443/", trace_id=TRACE)
    (request,) = server.requests
    assert request.headers["host"] == "p.example:443"
    assert request.url.port == 443


async def test_t08_sec01_https_ip_literal_has_no_sni_override() -> None:
    server = Server()
    await make_fetcher(server).fetch("https://8.8.8.8/", trace_id=TRACE)
    (request,) = server.requests
    assert "sni_hostname" not in request.extensions
    assert request.headers["host"] == "8.8.8.8"


async def test_t08_sec01_idn_host_resolved_in_ascii_form() -> None:
    dns = FakeDNS()
    server = Server()
    await make_fetcher(server, dns).fetch("https://bücher.example/", trace_id=TRACE)
    assert dns.calls == ["xn--bcher-kva.example"]
    assert server.requests[0].headers["host"] == "xn--bcher-kva.example"


def test_t08_sec04_policy_from_settings() -> None:
    s = Settings(fetch_max_bytes=2048, fetch_timeout_seconds=5, fetch_max_redirects=1)
    policy = FetchPolicy.from_settings(s)
    assert (policy.max_bytes, policy.timeout_seconds, policy.max_redirects) == (2048, 5.0, 1)
    assert policy.allowed_ports == frozenset({80, 443})
    fetcher = SafeFetcher.from_settings(s)
    assert fetcher.policy == policy


async def test_t08_sec01_default_resolver_used_for_literal_free_check() -> None:
    """The real system resolver is never consulted for IP literals."""
    from app.tools import fetch as fetch_mod

    called: list[str] = []

    async def spy(host: str, port: int) -> list[str]:
        called.append(host)
        return [PUBLIC_IP]

    fetcher = SafeFetcher(resolver=spy, transport=httpx.MockTransport(Server()))
    with pytest.raises(ToolBlocked):
        await fetcher.fetch("http://2130706433/", trace_id=TRACE)
    assert called == []
    assert fetch_mod.system_resolver is not None
