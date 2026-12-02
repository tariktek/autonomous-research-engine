"""Run `extract_document` in separate worker processes with a hard wall-clock timeout (SEC-04).

Parsing hostile HTML/PDF is the most expensive thing we do with untrusted bytes, and the
Researcher calls the extractor through `asyncio.to_thread`, which cannot be cancelled. A stuck
extraction in-process would therefore block cancellation and the run's time limit while the lease
keeps renewing. Here every extraction runs in a child process that is killed after
`timeout_seconds`; the calling thread always returns within that bound (+ kill/IPC margin).

Design (same on Windows and Linux):

* A small pool of persistent workers (`subprocess.Popen` of this interpreter in isolated mode),
  started lazily and restarted after a timeout or crash. A caller takes an idle worker from the
  pool, so concurrent callers never share one and the timeout measures only its own job.
* The child gets a scrubbed environment (no API keys, no DATABASE_URL), no stderr (pypdf/bs4
  warnings can quote document content), and on POSIX an address-space limit (`RLIMIT_AS`), no
  file writes and no core dumps. It also has its own watchdog, so it exits by itself if the parent
  dies mid-job.
* IPC is length-prefixed frames over stdin/stdout carrying JSON + raw bytes; nothing is pickled,
  so a compromised child cannot get code executed in the parent. The reply is validated as an
  `ExtractedDocument` before it is returned.

Errors come back as the original `ExtractionFailed` / `ToolBlocked` code; a timeout is
`ExtractionFailed("extract_timeout")`, a dead or misbehaving child
`ExtractionFailed("extract_crashed")`.
"""

import atexit
import contextlib
import json
import logging
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from pydantic import ValidationError

from app.schemas.evidence import ExtractedDocument, FetchResult
from app.tools.ports import ExtractionFailed, ToolBlocked, ToolError

if TYPE_CHECKING:
    from app.config import Settings

log = logging.getLogger(__name__)

_HEADER = struct.Struct(">I")
_MAX_REQUEST_FRAME = 64 * 1024 * 1024  # body is at most fetch_max_bytes (10 MB by default)
_MAX_REPLY_FRAME = 32 * 1024 * 1024  # extracted text is capped at 500k chars
_READY, _DOC, _ERR = b"R", b"D", b"E"
_CODE_CHARS = re.compile(r"[^a-z0-9_]")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
_ENV_KEEP = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
_BOOTSTRAP = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from app.tools.extract_isolated import child_main; child_main()"
)


# ------------------------------------------------------------------------------ framing


def _write_frame(stream: IO[bytes], payload: bytes) -> None:
    stream.write(_HEADER.pack(len(payload)))
    stream.write(payload)


def _read_exact(stream: IO[bytes], n: int) -> bytes | None:
    chunks: list[bytes] = []
    while n > 0:
        chunk = stream.read(n)
        if not chunk:
            return None
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream: IO[bytes], limit: int) -> bytes | None:
    """One frame, or None on EOF / oversized frame (the stream is then unusable)."""
    header = _read_exact(stream, _HEADER.size)
    if header is None:
        return None
    (length,) = _HEADER.unpack(header)
    if length > limit:
        return None
    return _read_exact(stream, length)


# -------------------------------------------------------------------------------- child


def _harden_child(max_memory_mb: int) -> None:
    if sys.platform == "win32":
        return  # no rlimit on Windows; the parent's timeout still applies
    import resource

    if max_memory_mb > 0:
        limit = max_memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _error_reply(exc: BaseException) -> bytes:
    if isinstance(exc, ToolError):
        kind = "blocked" if isinstance(exc, ToolBlocked) else "failed"
        info = {"kind": kind, "code": exc.code, "message": exc.message}
    elif isinstance(exc, MemoryError):
        info = {
            "kind": "failed",
            "code": "extract_memory",
            "message": "extraction ran out of memory",
        }
    else:
        info = {"kind": "failed", "code": "extract_crashed", "message": type(exc).__name__}
    return _ERR + json.dumps(info).encode("utf-8")


class _Watchdog:
    """Exits the child if one job runs far past the parent's timeout (e.g. the parent died
    before it could kill us). A Python thread gets the GIL between bytecodes, so this fires
    during pure-Python parsing loops."""

    def __init__(self) -> None:
        self._deadline: float | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._run, name="extract-watchdog", daemon=True).start()

    def arm(self, seconds: float) -> None:
        with self._lock:
            self._deadline = time.monotonic() + seconds

    def disarm(self) -> None:
        with self._lock:
            self._deadline = None

    def _run(self) -> None:
        while True:
            time.sleep(0.25)
            with self._lock:
                deadline = self._deadline
            if deadline is not None and time.monotonic() > deadline:
                os._exit(3)


def child_main() -> None:
    """Entry point of a worker process (started by `_Worker`; argv: root, max_memory_mb)."""
    import logging as _logging
    import warnings

    # stdout carries the protocol; anything else that prints goes to stderr (= devnull).
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    inp = sys.stdin.buffer
    warnings.simplefilter("ignore")
    _logging.disable(_logging.CRITICAL)

    from app.tools.extract import extract_document

    max_memory_mb = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    _harden_child(max_memory_mb)
    watchdog = _Watchdog()
    _write_frame(out, _READY)
    out.flush()
    while True:
        header = _read_frame(inp, _MAX_REQUEST_FRAME)
        body = _read_frame(inp, _MAX_REQUEST_FRAME) if header is not None else None
        if header is None or body is None:
            return  # parent closed the pipe
        try:
            meta = json.loads(header)
            watchdog.arm(float(meta.pop("hard_deadline_seconds")))
            passage_chars = int(meta.pop("passage_chars"))
            result = FetchResult.model_validate({**meta, "body": body})
            doc = extract_document(result, passage_chars=passage_chars)
            reply = _DOC + doc.model_dump_json().encode("utf-8")
        except BaseException as exc:  # everything is reported to the parent, nothing raised
            if isinstance(exc, KeyboardInterrupt | SystemExit):
                raise
            reply = _error_reply(exc)
        finally:
            watchdog.disarm()
        del body
        _write_frame(out, reply)
        out.flush()


# ------------------------------------------------------------------------------- parent


def _child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEEP}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class _Worker:
    """One child process; used by at most one caller at a time (the pool guarantees it)."""

    def __init__(self, max_memory_mb: int, startup_timeout: float) -> None:
        self._max_memory_mb = max_memory_mb
        self._startup_timeout = startup_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._replies: queue.Queue[bytes | None] = queue.Queue()
        self.started = 0  # number of processes started (tests, metrics)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _reader(self, stream: IO[bytes], replies: "queue.Queue[bytes | None]") -> None:
        try:
            while True:
                frame = _read_frame(stream, _MAX_REPLY_FRAME)
                replies.put(frame)
                if frame is None:
                    return
        except (OSError, ValueError):
            replies.put(None)

    def _start(self) -> None:
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW
        # Fixed argv: this interpreter + a constant bootstrap; nothing from the document.
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-I", "-c", _BOOTSTRAP, _PROJECT_ROOT, str(self._max_memory_mb)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_child_env(),
            cwd=_PROJECT_ROOT,
            creationflags=flags,
        )
        assert proc.stdout is not None
        self._proc = proc
        self._replies = queue.Queue()
        self.started += 1
        threading.Thread(
            target=self._reader,
            args=(proc.stdout, self._replies),
            name=f"extract-reader-{proc.pid}",
            daemon=True,
        ).start()
        try:
            frame = self._replies.get(timeout=self._startup_timeout)
        except queue.Empty:
            frame = None
        if frame != _READY:
            self.stop()
            raise ExtractionFailed("extract_unavailable", "extraction worker did not start")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        with contextlib.suppress(OSError):
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            log.warning("extraction worker did not exit after kill", extra={"pid": proc.pid})
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass

    def run(self, result: FetchResult, passage_chars: int, timeout: float) -> ExtractedDocument:
        if self._proc is None or self._proc.poll() is not None:
            self.stop()
            self._start()
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        meta = result.model_dump(mode="json", exclude={"body"})
        meta["passage_chars"] = passage_chars
        meta["hard_deadline_seconds"] = timeout * 2 + 5
        try:
            _write_frame(proc.stdin, json.dumps(meta).encode("utf-8"))
            _write_frame(proc.stdin, result.body)
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            self.stop()
            raise ExtractionFailed("extract_crashed", "extraction worker is gone") from exc
        try:
            reply = self._replies.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise ExtractionFailed(
                "extract_timeout", f"extraction exceeded {timeout:g}s and was killed"
            ) from None
        if reply is None:
            self.stop()
            raise ExtractionFailed("extract_crashed", "extraction worker died")
        return _decode_reply(reply, self)


def _decode_reply(reply: bytes, worker: _Worker) -> ExtractedDocument:
    tag, payload = reply[:1], reply[1:]
    if tag == _DOC:
        try:
            return ExtractedDocument.model_validate_json(payload)
        except ValidationError as exc:
            worker.stop()
            raise ExtractionFailed("extract_crashed", "extraction worker sent bad output") from exc
    if tag == _ERR:
        try:
            info: dict[str, Any] = json.loads(payload)
            kind, code, message = str(info["kind"]), str(info["code"]), str(info["message"])
        except (ValueError, KeyError, TypeError) as exc:
            worker.stop()
            raise ExtractionFailed("extract_crashed", "extraction worker sent bad output") from exc
        code = _CODE_CHARS.sub("", code.lower())[:40] or "extract_crashed"
        message = _CONTROL_CHARS.sub(" ", message)[:200]
        if kind == "blocked":
            raise ToolBlocked(code, message)
        raise ExtractionFailed(code, message)
    worker.stop()
    raise ExtractionFailed("extract_crashed", "extraction worker sent bad output")


class IsolatedExtractor:
    """`Extractor` that runs `extract_document` in a pool of child processes with a hard
    timeout. Synchronous and thread-safe: the Researcher calls it from worker threads."""

    def __init__(
        self,
        *,
        passage_chars: int = 1200,
        timeout_seconds: float = 15.0,
        max_memory_mb: int = 512,
        workers: int = 2,
        startup_timeout_seconds: float = 60.0,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.passage_chars = passage_chars
        self.timeout_seconds = timeout_seconds
        self._workers = [_Worker(max_memory_mb, startup_timeout_seconds) for _ in range(workers)]
        self._idle: queue.LifoQueue[_Worker] = queue.LifoQueue()
        for worker in self._workers:
            self._idle.put(worker)
        self._closed = False
        _live.add(self)

    @classmethod
    def from_settings(cls, settings: "Settings") -> "IsolatedExtractor":
        return cls(
            passage_chars=settings.research_passage_chars,
            timeout_seconds=settings.extract_timeout_seconds,
            max_memory_mb=settings.extract_max_memory_mb,
            workers=settings.extract_workers,
        )

    def __call__(self, result: FetchResult) -> ExtractedDocument:
        if self._closed:
            raise ExtractionFailed("extract_unavailable", "extractor is closed")
        worker = self._idle.get()
        try:
            if self._closed:
                raise ExtractionFailed("extract_unavailable", "extractor is closed")
            return worker.run(result, self.passage_chars, self.timeout_seconds)
        finally:
            self._idle.put(worker)

    def close(self) -> None:
        """Kill all worker processes. Further calls raise `extract_unavailable`."""
        self._closed = True
        for worker in self._workers:
            worker.stop()

    def __enter__(self) -> "IsolatedExtractor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


_live: "weakref.WeakSet[IsolatedExtractor]" = weakref.WeakSet()


@atexit.register
def _close_all() -> None:
    for extractor in list(_live):
        extractor.close()
