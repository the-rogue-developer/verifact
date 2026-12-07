"""Structured (JSON-lines) logs.

Privacy rule: a log line NEVER contains the message text, the extracted claims
or a feedback comment, not even scrubbed (M4 stores scrubbed text only in the
feedback table, with consent). Only these whitelisted fields are written, so a
field holding user text can't slip in by accident.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

ALLOWED_FIELDS = {
    "request_id", "method", "path", "status", "latency_ms", "verdict", "language", "claims", "cache",
    "backend", "client", "error", "fallback", "seconds", "threads", "workers", "cache_backend", "limit",
    "passages", "reason", "channel", "written", "dropped", "database", "rating", "scrubbed", "attempt",
}


class JsonFormatter(logging.Formatter):
    def __init__(self, allowed: frozenset[str] | set[str] = frozenset(ALLOWED_FIELDS)):
        super().__init__()
        self.allowed = frozenset(allowed)       # the Telegram bot passes its own list (verifact.bot.logs)

    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", {}) or {}
        line = {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
                "level": record.levelname, "logger": record.name, "event": record.getMessage()}
        line.update({key: value for key, value in fields.items() if key in self.allowed})
        dropped = sorted(set(fields) - self.allowed)
        if dropped:
            line["dropped_fields"] = dropped
        # Exceptions are logged as their type only: an exception message can quote its input.
        if record.exc_info and record.exc_info[0] is not None:
            line["error"] = record.exc_info[0].__name__
        return json.dumps(line, ensure_ascii=False)


def configure_logging(level: str = "INFO", stream=None, allowed: set[str] | None = None) -> logging.Handler:
    """Send the verifact.* loggers to one JSON handler (idempotent). `allowed`: the field list (API's by default)."""
    root = logging.getLogger("verifact")
    for handler in list(root.handlers):
        if getattr(handler, "_verifact_json", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter(ALLOWED_FIELDS if allowed is None else allowed))
    handler._verifact_json = True
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    return handler


def event(logger: logging.Logger, name: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, name, extra={"fields": fields})
