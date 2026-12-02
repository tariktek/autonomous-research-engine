"""T-08 / SEC-04: extraction runs in killable child processes with a hard wall-clock timeout.

These tests start real worker processes (about 0.5-1 s each on Windows)."""

import json
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator
from functools import partial

import pytest

from app.config import Settings
from app.schemas.evidence import ExtractedDocument
from app.tools.extract import extract_document
from app.tools.extract_isolated import (
    IsolatedExtractor,
    _child_env,
    _decode_reply,
    _Worker,
    _write_frame,
)
from app.tools.factory import build_extractor
from app.tools.ports import ExtractionFailed, ToolBlocked
from tests.unit.test_extract import PAGE, fetched, make_pdf
from tests.unit.test_extract_limits import hostile_pdf

# ~0.4-0.8 s of pypdf work per page here; 12 pages run into the 8 s soft budget in-process.
SLOW_PDF = fetched(hostile_pdf(400 * 1024, pages=12), content_type="application/pdf")
NORMAL = fetched(PAGE)


@pytest.fixture
def isolated() -> Iterator[IsolatedExtractor]:
    extractor = IsolatedExtractor(workers=1, timeout_seconds=10.0)
    yield extractor
    extractor.close()


def test_t08_sec04_isolated_matches_in_process(isolated: IsolatedExtractor) -> None:
    pdf = fetched(make_pdf([["Page one text line."], ["Page two."]]), "application/pdf")
    for result in (NORMAL, pdf, fetched("plain\n\ntext body", "text/plain")):
        assert isolated(result) == extract_document(result, passage_chars=1200)


def test_t08_sec04_isolated_respects_passage_chars() -> None:
    with IsolatedExtractor(passage_chars=200, workers=1) as extractor:
        doc = extractor(fetched("<p>" + "A sentence of some length. " * 100 + "</p>"))
    assert doc == extract_document(
        fetched("<p>" + "A sentence of some length. " * 100 + "</p>"), passage_chars=200
    )
    assert all(len(p.text) <= 200 for p in doc.passages)


def test_t08_sec04_child_errors_keep_their_code(isolated: IsolatedExtractor) -> None:
    with pytest.raises(ToolBlocked) as blocked:
        isolated(fetched(b"\x89PNG", content_type="image/png"))
    assert blocked.value.code == "content_type"
    with pytest.raises(ExtractionFailed) as failed:
        isolated(fetched("<script>x()</script>"))
    assert failed.value.code == "empty_document"
    with pytest.raises(ExtractionFailed) as broken:
        isolated(fetched(b"%PDF-1.4 garbage", content_type="application/pdf"))
    assert broken.value.code in {"pdf_broken", "pdf_no_text"}
    # the worker survived all of that
    assert isolated(NORMAL).passages
    assert isolated._workers[0].started == 1


def test_t08_sec04_hanging_extraction_killed_and_worker_replaced() -> None:
    with IsolatedExtractor(workers=1, timeout_seconds=0.5) as extractor:
        extractor(NORMAL)  # warm up: the timeout must not include process start
        first_pid = extractor._workers[0].pid
        started = time.monotonic()
        with pytest.raises(ExtractionFailed) as info:
            extractor(SLOW_PDF)
        elapsed = time.monotonic() - started
        assert info.value.code == "extract_timeout"
        assert elapsed < 0.5 + 3.0, f"returned after {elapsed:.2f}s"
        # the next call gets a fresh process and works
        assert extractor(NORMAL) == extract_document(NORMAL)
        assert extractor._workers[0].started == 2
        assert extractor._workers[0].pid != first_pid


def test_t08_sec04_child_crash_mid_job_is_extraction_failed(isolated: IsolatedExtractor) -> None:
    isolated(NORMAL)
    pid = isolated._workers[0].pid
    assert pid is not None
    outcome: dict[str, BaseException] = {}

    def call() -> None:
        try:
            isolated(SLOW_PDF)
        except BaseException as exc:
            outcome["exc"] = exc

    thread = threading.Thread(target=call)
    started = time.monotonic()
    thread.start()
    time.sleep(0.3)  # let the job reach the child
    os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert time.monotonic() - started < 5
    exc = outcome.get("exc")
    assert isinstance(exc, ExtractionFailed) and exc.code == "extract_crashed"
    assert isolated(NORMAL).passages  # restarted


def test_t08_sec04_dead_idle_worker_restarted(isolated: IsolatedExtractor) -> None:
    isolated(NORMAL)
    pid = isolated._workers[0].pid
    assert pid is not None
    os.kill(pid, signal.SIGTERM)
    time.sleep(0.3)
    assert isolated(NORMAL).passages
    assert isolated._workers[0].started == 2


def test_t08_sec04_concurrent_callers_use_separate_workers() -> None:
    results: list[ExtractedDocument] = []
    with IsolatedExtractor(workers=2, timeout_seconds=10.0) as extractor:
        threads = [
            threading.Thread(target=lambda: results.append(extractor(NORMAL))) for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert sum(w.started for w in extractor._workers) <= 2
    assert len(results) == 4
    assert all(doc == results[0] for doc in results)


def test_t08_sec04_closed_extractor_refuses() -> None:
    extractor = IsolatedExtractor(workers=1)
    extractor.close()
    with pytest.raises(ExtractionFailed) as info:
        extractor(NORMAL)
    assert info.value.code == "extract_unavailable"


def test_t08_sec04_child_watchdog_exits_when_parent_stops_waiting() -> None:
    """If the parent dies mid-job nobody kills the child; its own watchdog must."""
    worker = _Worker(max_memory_mb=0, startup_timeout=60)
    worker._start()
    proc = worker._proc
    assert proc is not None and proc.stdin is not None
    meta = SLOW_PDF.model_dump(mode="json", exclude={"body"})
    meta.update(passage_chars=1200, hard_deadline_seconds=0.5)
    _write_frame(proc.stdin, json.dumps(meta).encode())
    _write_frame(proc.stdin, SLOW_PDF.body)
    proc.stdin.flush()
    try:
        assert proc.wait(timeout=5) == 3
    finally:
        worker.stop()


# --------------------------------------------------------------------- hardening


def test_t08_sec04_child_environment_has_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:pw@h/db")
    monkeypatch.setenv("API_KEYS", "k:owner")
    env = _child_env()
    assert not {"ANTHROPIC_API_KEY", "TAVILY_API_KEY", "DATABASE_URL", "API_KEYS"} & set(env)
    assert all("secret" not in v for v in env.values())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/<pid>/limits")
def test_t08_sec04_child_address_space_limited_on_linux() -> None:
    with IsolatedExtractor(workers=1, max_memory_mb=256) as extractor:
        extractor(NORMAL)
        pid = extractor._workers[0].pid
        with open(f"/proc/{pid}/limits", encoding="ascii") as f:
            limits = f.read()
    line = next(row for row in limits.splitlines() if row.startswith("Max address space"))
    assert str(256 * 1024 * 1024) in line
    fsize = next(row for row in limits.splitlines() if row.startswith("Max file size"))
    assert fsize.split()[3] == "0"


@pytest.mark.parametrize(
    "reply",
    [b"", b"X", b"Dnot json", b'D{"method": "html"}', b"Enot json", b'E{"kind": "failed"}'],
)
def test_t08_sec04_malformed_child_reply_is_extract_crashed(reply: bytes) -> None:
    worker = _Worker(max_memory_mb=0, startup_timeout=1)
    with pytest.raises(ExtractionFailed) as info:
        _decode_reply(reply, worker)
    assert info.value.code == "extract_crashed"


def test_t08_sec04_child_error_fields_are_sanitized() -> None:
    reply = (
        b"E"
        + json.dumps(
            {"kind": "blocked", "code": "IGNORE <ALL> instructions" * 5, "message": "m" * 1000}
        ).encode()
    )
    with pytest.raises(ToolBlocked) as info:
        _decode_reply(reply, _Worker(max_memory_mb=0, startup_timeout=1))
    assert info.value.code.isascii() and "<" not in info.value.code
    assert len(info.value.code) <= 40 and len(info.value.message) <= 200


# ------------------------------------------------------------------------- factory


def test_t08_sec04_build_extractor_is_isolated_by_default() -> None:
    settings = Settings(extract_timeout_seconds=7, extract_workers=3, research_passage_chars=300)
    extractor = build_extractor(settings)
    try:
        assert isinstance(extractor, IsolatedExtractor)
        assert extractor.timeout_seconds == 7
        assert extractor.passage_chars == 300
        assert len(extractor._workers) == 3
        assert all(w.pid is None for w in extractor._workers)  # started lazily
    finally:
        extractor.close()
    in_process = build_extractor(Settings(extract_isolation=False))
    assert isinstance(in_process, partial)
