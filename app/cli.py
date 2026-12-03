"""Minimal CLI client for the REST API (UI-01, UI-02, UI-04). `are --help`.

`are run` / `are watch` follow the run over Server-Sent Events, reconnecting with
`Last-Event-ID` after a dropped connection; if the stream is unavailable they fall back to
polling the JSON event feed. `are report` downloads the cited report, `are claims` lists the
verified claims.
"""

import json
import os
import time
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from app.textsafe import strip_unsafe

cli = typer.Typer(no_args_is_help=True, help="Autonomous Research Engine CLI")

ApiUrl = Annotated[str, typer.Option(envvar="ARE_API_URL")]
ApiKey = Annotated[str, typer.Option(envvar="ARE_API_KEY")]

TERMINAL = {"COMPLETED", "PARTIAL", "FAILED", "CANCELLED"}
EXIT_REPORT_NOT_READY = 2
MAX_RECONNECTS = 5  # consecutive failed SSE connections before falling back to polling
MAX_RETRY_SECONDS = 30.0
# Server keep-alives arrive every ~15 s; a silent connection for this long is considered dead.
SSE_READ_TIMEOUT = 60.0

# Tests inject an httpx transport here (e.g. httpx.MockTransport).
_transport: httpx.BaseTransport | None = None


def _client(api_url: str, api_key: str) -> httpx.Client:
    return httpx.Client(
        base_url=api_url, headers={"X-API-Key": api_key}, timeout=30.0, transport=_transport
    )


def _check(resp: httpx.Response) -> dict[str, Any]:
    if resp.status_code >= 400:
        typer.secho(
            f"HTTP {resp.status_code}: {strip_unsafe(resp.text[:2000])}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    data: dict[str, Any] = resp.json()
    return data


@cli.command()
def run(
    topic: str,
    language: Annotated[str, typer.Option()] = "tr",
    max_tasks: Annotated[int, typer.Option()] = 6,
    max_seconds: Annotated[int, typer.Option()] = 300,
    max_cost_usd: Annotated[float, typer.Option()] = 1.0,
    watch: Annotated[bool, typer.Option()] = True,
    idempotency_key: Annotated[str | None, typer.Option()] = None,
    api_url: ApiUrl = "http://localhost:8000",
    api_key: ApiKey = "dev-key",
) -> None:
    """Start a research run (and follow it with --watch, the default)."""
    body = {
        "topic": topic,
        "language": language,
        "limits": {
            "max_tasks": max_tasks,
            "max_seconds": max_seconds,
            "max_cost_usd": str(max_cost_usd),
        },
    }
    headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
    with _client(api_url, api_key) as c:
        data = _check(c.post("/v1/runs", json=body, headers=headers))
    typer.echo(f"run_id={data['run_id']} status={data['status']}")
    if watch:
        _watch(data["run_id"], api_url, api_key)


@cli.command()
def status(
    run_id: str, api_url: ApiUrl = "http://localhost:8000", api_key: ApiKey = "dev-key"
) -> None:
    """Show run status, progress and usage."""
    with _client(api_url, api_key) as c:
        typer.echo(json.dumps(_check(c.get(f"/v1/runs/{run_id}")), indent=2, ensure_ascii=False))


@cli.command()
def cancel(
    run_id: str, api_url: ApiUrl = "http://localhost:8000", api_key: ApiKey = "dev-key"
) -> None:
    """Request cancellation."""
    with _client(api_url, api_key) as c:
        typer.echo(_check(c.post(f"/v1/runs/{run_id}/cancel")))


@cli.command()
def watch(
    run_id: str, api_url: ApiUrl = "http://localhost:8000", api_key: ApiKey = "dev-key"
) -> None:
    """Follow the event stream until the run ends."""
    _watch(run_id, api_url, api_key)


class ReportFormat(StrEnum):
    md = "md"
    json = "json"


@cli.command()
def report(
    run_id: str,
    fmt: Annotated[ReportFormat, typer.Option("--format", "-f")] = ReportFormat.md,
    out: Annotated[Path | None, typer.Option("--out", "-o", dir_okay=False)] = None,
    api_url: ApiUrl = "http://localhost:8000",
    api_key: ApiKey = "dev-key",
) -> None:
    """Download the latest report as Markdown or JSON (to stdout or --out PATH)."""
    api_format = "markdown" if fmt == ReportFormat.md else "json"
    with _client(api_url, api_key) as c:
        resp = c.get(f"/v1/runs/{run_id}/report", params={"format": api_format})
        if resp.status_code == 409:
            state = _check(c.get(f"/v1/runs/{run_id}"))["status"]
            msg = (
                f"no report: the run ended with status={state}"
                if state in TERMINAL
                else f"report not ready yet (status={state})"
            )
            typer.secho(msg, fg=typer.colors.YELLOW, err=True)
            raise typer.Exit(EXIT_REPORT_NOT_READY)
        if fmt == ReportFormat.json:
            text = json.dumps(_check(resp), indent=2, ensure_ascii=False) + "\n"
        else:
            _check_status(resp)
            text = resp.text
    # Report text comes from web pages and LLM output: no terminal escape sequences (SEC-02).
    text = strip_unsafe(text)
    if out is None:
        typer.echo(text, nl=False)
        return
    out.write_text(text, encoding="utf-8")
    typer.echo(f"saved {out}")


@cli.command()
def claims(
    run_id: str,
    include_superseded: Annotated[bool, typer.Option()] = False,
    width: Annotated[int, typer.Option(help="Max characters of claim text")] = 80,
    api_url: ApiUrl = "http://localhost:8000",
    api_key: ApiKey = "dev-key",
) -> None:
    """List verified claims: verdict, task, number of cited passages, text."""
    with _client(api_url, api_key) as c:
        data = _check(
            c.get(
                f"/v1/runs/{run_id}/claims",
                params={"include_superseded": str(include_superseded).lower()},
            )
        )
    items: list[dict[str, Any]] = data["items"]
    typer.echo(f"{'VERDICT':<13} {'TASK':<6} {'CIT':>3}  TEXT")
    for item in items:
        text = " ".join(strip_unsafe(str(item["text"])).split())
        if len(text) > width:
            text = text[: max(width - 1, 1)] + "…"
        typer.echo(f"{item['verdict']:<13} {item['task_key']:<6} {len(item['links']):>3}  {text}")
    typer.echo(f"{len(items)} claim(s)")


# ------------------------------------------------------------------------- watching


def _check_status(resp: httpx.Response) -> None:
    if resp.status_code >= 400:
        _check(resp)


def _print_event(seq: int, event_type: str, payload: Any) -> None:
    line = f"[{seq:>3}] {event_type:<16} {json.dumps(payload, ensure_ascii=False)}"
    typer.echo(strip_unsafe(line))


class SseUnavailable(Exception):
    """The server did not answer with an event stream (fall back to polling)."""


def _sse_frames(lines: Iterator[str]) -> Iterator[dict[str, str]]:
    """Parse SSE lines into frames ({field: value}); comments (keep-alives) are dropped."""
    frame: dict[str, str] = {}
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            if frame:
                yield frame
            frame = {}
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        frame[name] = frame[name] + "\n" + value if name == "data" and name in frame else value
    if frame:
        yield frame


class _Follower:
    """Follows one run over SSE; remembers the last event id and the server's retry hint."""

    def __init__(self, client: httpx.Client, run_id: str, after: int = 0) -> None:
        self.client = client
        self.run_id = run_id
        self.after = after
        self.retry_seconds = 1.0

    def stream_once(self) -> None:
        """One SSE connection: print events until the server ends the stream."""
        headers = {"Accept": "text/event-stream"}
        if self.after:
            headers["Last-Event-ID"] = str(self.after)
        timeout = httpx.Timeout(30.0, read=SSE_READ_TIMEOUT)
        url = f"/v1/runs/{self.run_id}/events"
        with self.client.stream("GET", url, headers=headers, timeout=timeout) as resp:
            if resp.status_code >= 400:
                resp.read()
                _check(resp)
            if not resp.headers.get("content-type", "").startswith("text/event-stream"):
                raise SseUnavailable(resp.headers.get("content-type", ""))
            for frame in _sse_frames(resp.iter_lines()):
                if "retry" in frame and frame["retry"].isdigit():
                    self.retry_seconds = min(int(frame["retry"]) / 1000, MAX_RETRY_SECONDS)
                if "id" not in frame or not frame["id"].isdigit():
                    continue
                seq = int(frame["id"])
                if seq <= self.after:
                    continue  # never print an event twice
                try:
                    data = json.loads(frame.get("data", "{}"))
                except json.JSONDecodeError:
                    data = {}
                payload = data.get("payload", {}) if isinstance(data, dict) else {}
                _print_event(seq, frame.get("event", "message"), payload)
                self.after = seq

    def follow(self) -> None:
        """Stream until the run is terminal, reconnecting with Last-Event-ID. Raises
        SseUnavailable when the stream keeps failing or is not offered."""
        failures = 0
        while True:
            try:
                self.stream_once()
                failures = 0
            except httpx.TransportError as exc:
                failures += 1
                if failures > MAX_RECONNECTS:
                    raise SseUnavailable(type(exc).__name__) from exc
                typer.secho(
                    f"stream interrupted ({type(exc).__name__}); reconnecting after "
                    f"event {self.after}",
                    fg=typer.colors.YELLOW,
                    err=True,
                )
                time.sleep(self.retry_seconds)
                continue
            # The server ends a stream once the run is terminal (or on a server-side error).
            if _check(self.client.get(f"/v1/runs/{self.run_id}"))["status"] in TERMINAL:
                return
            time.sleep(self.retry_seconds)


def _poll(c: httpx.Client, run_id: str, after: int) -> None:
    interval = float(os.environ.get("ARE_POLL_SECONDS", "1.0"))
    while True:
        page = _check(c.get(f"/v1/runs/{run_id}/events", params={"after": after}))
        for ev in page["events"]:
            _print_event(ev["seq"], ev["event_type"], ev["payload"])
        after = page["next_after"]
        if page["terminal"] and not page["events"]:
            return
        time.sleep(interval)


def _watch(run_id: str, api_url: str, api_key: str) -> None:
    with _client(api_url, api_key) as c:
        follower = _Follower(c, run_id)
        try:
            follower.follow()
        except SseUnavailable:
            typer.secho("event stream unavailable; polling", fg=typer.colors.YELLOW, err=True)
            _poll(c, run_id, follower.after)
        final = _check(c.get(f"/v1/runs/{run_id}"))
        has_report = (
            c.get(f"/v1/runs/{run_id}/report", params={"format": "markdown"}).status_code == 200
        )
    typer.echo(f"status={final['status']} reason={final['partial_reason']} usage={final['usage']}")
    if has_report:
        typer.echo(f"report ready: are report {run_id} --format md")


def main() -> None:
    cli()
