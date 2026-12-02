"""Minimal CLI client for the REST API (UI-01). `are --help`."""

import json
import os
import time
from typing import Annotated, Any

import httpx
import typer

cli = typer.Typer(no_args_is_help=True, help="Autonomous Research Engine CLI")

ApiUrl = Annotated[str, typer.Option(envvar="ARE_API_URL")]
ApiKey = Annotated[str, typer.Option(envvar="ARE_API_KEY")]


def _client(api_url: str, api_key: str) -> httpx.Client:
    return httpx.Client(base_url=api_url, headers={"X-API-Key": api_key}, timeout=30.0)


def _check(resp: httpx.Response) -> dict[str, Any]:
    if resp.status_code >= 400:
        typer.secho(f"HTTP {resp.status_code}: {resp.text}", fg=typer.colors.RED, err=True)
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
    """Start a research run."""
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
    """Follow the event feed until the run ends."""
    _watch(run_id, api_url, api_key)


def _watch(run_id: str, api_url: str, api_key: str) -> None:
    after = 0
    interval = float(os.environ.get("ARE_POLL_SECONDS", "1.0"))
    with _client(api_url, api_key) as c:
        while True:
            page = _check(c.get(f"/v1/runs/{run_id}/events", params={"after": after}))
            for ev in page["events"]:
                typer.echo(f"[{ev['seq']:>3}] {ev['event_type']:<16} {json.dumps(ev['payload'])}")
            after = page["next_after"]
            if page["terminal"] and not page["events"]:
                break
            time.sleep(interval)
        final = _check(c.get(f"/v1/runs/{run_id}"))
    typer.echo(f"status={final['status']} reason={final['partial_reason']} usage={final['usage']}")


def main() -> None:
    cli()
