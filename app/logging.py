"""Structured JSON logging (NFR-03).

Log calls pass context through `extra={...}`; known keys are emitted as top-level JSON fields.
Never log raw document content or personal data.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

CONTEXT_KEYS = (
    "run_id",
    "task_id",
    "trace_id",
    "request_id",
    "node",
    "provider",
    "model",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "status",
    "worker_id",
    "error_code",
    "what",
    "attempt",
    "delay",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in CONTEXT_KEYS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = str(value) if not isinstance(value, int | float) else value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
