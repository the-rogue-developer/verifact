"""The bot's JSON logs: the API's formatter (verifact.api.logs) with the bot's own field allow-list.

Never logged: message text, claims, raw Telegram user or chat IDs (only an 8-hex salted hash, `user`),
the bot token and the API key. Two leaks are closed here on purpose:
  * httpx logs every request URL at INFO, and a Telegram URL contains the token (/bot<TOKEN>/...).
    Its loggers are cut off.
  * An exception's text can contain the URL too, so errors are logged as their type only, and the
    process-wide excepthook prints only the type.
"""

from __future__ import annotations

import json
import logging
import sys

from ..api.logs import configure_logging, event  # noqa: F401 - event is re-exported for the bot modules

ALLOWED_FIELDS = {
    "user", "kind", "status", "error", "verdict", "language", "claims", "cached", "queue", "seconds",
    "retry_after", "backoff_s", "username", "limit", "secret", "exit_code", "api_ms", "updates", "down_s",
    "rating", "reason",
}


def silence_http_libraries() -> None:
    for name in ("httpx", "httpcore"):
        logger = logging.getLogger(name)
        logger.handlers = [logging.NullHandler()]
        logger.propagate = False
        logger.setLevel(logging.CRITICAL)


def safe_excepthook(kind, value, traceback) -> None:     # noqa: ARG001 - the value and traceback may hold secrets
    sys.stderr.write(json.dumps({"level": "CRITICAL", "logger": "verifact.bot", "event": "uncaught_exception",
                                 "error": kind.__name__}) + "\n")


def setup(level: str = "INFO", stream=None) -> logging.Handler:
    silence_http_libraries()
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)   # "Task exception was never retrieved" + traceback
    sys.excepthook = safe_excepthook
    return configure_logging(level, stream, allowed=ALLOWED_FIELDS)
