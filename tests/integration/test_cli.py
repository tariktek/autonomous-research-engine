"""CLI against a scripted HTTP server (httpx.MockTransport): watch over SSE with reconnect and
polling fallback, report download, claims listing (UI-01, UI-02, UI-04, T-11)."""

import json
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from app import cli as cli_module
from app.cli import cli

RUN_ID = str(uuid.uuid4())
runner = CliRunner()

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list[httpx.Request]]:
    """Route the CLI's HTTP client to `handler`; returns the list of requests it saw."""

    def install(handler: Handler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        monkeypatch.setattr(cli_module, "_transport", httpx.MockTransport(record))
        monkeypatch.setenv("ARE_POLL_SECONDS", "0")
        return seen

    return install


def frame(seq: int, event_type: str, payload: dict[str, Any] | None = None) -> str:
    data = {"seq": seq, "event_type": event_type, "payload": payload or {}, "created_at": "x"}
    return f"id: {seq}\nevent: {event_type}\ndata: {json.dumps(data)}\n\n"


class BrokenStream(httpx.SyncByteStream):
    """Delivers some bytes, then the connection drops."""

    def __init__(self, body: str) -> None:
        self.body = body

    def __iter__(self) -> Iterator[bytes]:
        yield self.body.encode()
        raise httpx.ReadError("connection reset")


SSE_HEADERS = {"content-type": "text/event-stream"}


def run_json(status: str, reason: str | None = None) -> httpx.Response:
    return httpx.Response(
        200, json={"status": status, "partial_reason": reason, "usage": {"llm_calls": 1}}
    )


def not_ready() -> httpx.Response:
    return httpx.Response(
        409, json={"error": {"code": "report_not_ready", "message": "x"}, "request_id": "r"}
    )


def is_sse(request: httpx.Request) -> bool:
    return "text/event-stream" in request.headers.get("accept", "")


def test_t11_ui02_cli_watch_reconnects_with_last_event_id(
    serve: Callable[[Handler], list[httpx.Request]],
) -> None:
    sse_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sse_calls
        path = request.url.path
        if path.endswith("/events") and is_sse(request):
            sse_calls += 1
            if sse_calls == 1:
                body = "retry: 0\n\n" + frame(1, "run_created") + ": keep-alive\n\n"
                body += frame(2, "node_started", {"node": "planner"})
                return httpx.Response(200, headers=SSE_HEADERS, stream=BrokenStream(body))
            # Replays event 2 too: the CLI must not print it twice.
            body = "retry: 0\n\n" + frame(2, "node_started") + frame(3, "run_finished")
            return httpx.Response(200, headers=SSE_HEADERS, text=body)
        if path.endswith("/report"):
            return httpx.Response(200, text="# report")
        if path == f"/v1/runs/{RUN_ID}":
            return run_json("PARTIAL", "budget")
        return httpx.Response(500)

    seen = serve(handler)
    result = runner.invoke(cli, ["watch", RUN_ID])
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert out.count("[  1] run_created") == 1
    assert out.count("[  2] node_started") == 1 and '{"node": "planner"}' in out
    assert out.count("[  3] run_finished") == 1
    assert "status=PARTIAL reason=budget" in out
    assert f"are report {RUN_ID} --format md" in out
    sse = [r for r in seen if is_sse(r)]
    assert len(sse) == 2
    assert "last-event-id" not in sse[0].headers
    assert sse[1].headers["last-event-id"] == "2"


def test_t11_ui02_cli_watch_falls_back_to_polling(
    serve: Callable[[Handler], list[httpx.Request]],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/events"):
            if is_sse(request):  # an older server: JSON instead of a stream
                return httpx.Response(200, json={"events": []})
            after = int(request.url.params.get("after", "0"))
            events = [
                {"seq": s, "event_type": t, "payload": {}, "created_at": "x"}
                for s, t in ((1, "run_created"), (2, "run_cancelled"))
                if s > after
            ]
            return httpx.Response(
                200,
                json={
                    "run_id": RUN_ID,
                    "events": events,
                    "next_after": events[-1]["seq"] if events else after,
                    "terminal": True,
                },
            )
        if path.endswith("/report"):
            return not_ready()
        return run_json("CANCELLED")

    serve(handler)
    result = runner.invoke(cli, ["watch", RUN_ID])
    assert result.exit_code == 0, result.output
    assert "[  1] run_created" in result.stdout and "[  2] run_cancelled" in result.stdout
    assert "status=CANCELLED" in result.stdout
    assert "are report" not in result.stdout
    assert "polling" in result.stderr


def test_t10_cli_watch_unknown_run_exits_1(
    serve: Callable[[Handler], list[httpx.Request]],
) -> None:
    serve(
        lambda r: httpx.Response(
            404, json={"error": {"code": "not_found", "message": "run not found"}}
        )
    )
    result = runner.invoke(cli, ["watch", RUN_ID])
    assert result.exit_code == 1
    assert "HTTP 404" in result.stderr


def test_t11_cli_run_watch_starts_and_follows(
    serve: Callable[[Handler], list[httpx.Request]],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"run_id": RUN_ID, "status": "QUEUED"})
        if request.url.path.endswith("/events"):
            return httpx.Response(200, headers=SSE_HEADERS, text=frame(1, "run_finished"))
        if request.url.path.endswith("/report"):
            return httpx.Response(200, text="# r")
        return run_json("COMPLETED")

    seen = serve(handler)
    result = runner.invoke(cli, ["run", "ESP32 vs STM32", "--language", "en"])
    assert result.exit_code == 0, result.output
    assert f"run_id={RUN_ID} status=QUEUED" in result.stdout
    assert "[  1] run_finished" in result.stdout and "status=COMPLETED" in result.stdout
    assert json.loads(seen[0].content)["topic"] == "ESP32 vs STM32"


# --------------------------------------------------------------------------- report


@pytest.mark.parametrize(
    ("status", "message"),
    [
        ("RESEARCHING", "report not ready yet (status=RESEARCHING)"),
        ("FAILED", "no report: the run ended with status=FAILED"),
    ],
)
def test_ui04_cli_report_not_ready_exits_2(
    serve: Callable[[Handler], list[httpx.Request]], status: str, message: str
) -> None:
    serve(lambda r: not_ready() if r.url.path.endswith("/report") else run_json(status))
    result = runner.invoke(cli, ["report", RUN_ID])
    assert result.exit_code == 2
    assert message in result.stderr


def test_ui04_cli_report_markdown_to_file(
    serve: Callable[[Handler], list[httpx.Request]], tmp_path: Path
) -> None:
    md = "# Rapor\n\nÖzet [S1]\n"
    seen = serve(lambda r: httpx.Response(200, text=md, headers={"content-type": "text/markdown"}))
    target = tmp_path / "report.md"
    result = runner.invoke(cli, ["report", RUN_ID, "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert target.read_text(encoding="utf-8") == md
    assert seen[0].url.params["format"] == "markdown"


def test_ui04_cli_report_json_to_stdout(
    serve: Callable[[Handler], list[httpx.Request]],
) -> None:
    body = {"report_id": "r", "version": 2, "markdown": "#", "report": {}}
    seen = serve(lambda r: httpx.Response(200, json=body))
    result = runner.invoke(cli, ["report", RUN_ID, "--format", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == body
    assert seen[0].url.params["format"] == "json"


# --------------------------------------------------------------------------- claims


def test_ev04_cli_claims_table(serve: Callable[[Handler], list[httpx.Request]]) -> None:
    long_text = "word " * 40
    items = [
        {"verdict": "SUPPORTED", "task_key": "t1", "text": "A is 42", "links": [{}, {}]},
        {"verdict": "CONTRADICTED", "task_key": "t2", "text": long_text, "links": [{}]},
    ]
    seen = serve(lambda r: httpx.Response(200, json={"run_id": RUN_ID, "items": items}))
    result = runner.invoke(cli, ["claims", RUN_ID, "--width", "20", "--include-superseded"])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["VERDICT", "TASK", "CIT", "TEXT"]
    assert lines[1].split()[:4] == ["SUPPORTED", "t1", "2", "A"]
    assert lines[2].startswith("CONTRADICTED") and lines[2].endswith("…")
    assert len(lines[2][26:]) == 20  # columns 13 + 1 + 6 + 1 + 3 + 2, then the text
    assert lines[-1] == "2 claim(s)"
    assert seen[0].url.params["include_superseded"] == "true"
