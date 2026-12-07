"""The data store (M4): the check log and feedback in Postgres. See docs/plans/m4.md and docs/operations.md,
"Database".

The check log is optional for the API. It is on only when both secret files are readable in
``store.secrets_dir`` (a directory bind-mounted read-only into the API container):

    db_password        the password of the role verifact_app (INSERT only)
    checklog_hmac_key  the key of message_hmac

A missing directory or file means "check log off", never "API won't start": that is the lesson of the
2026-12-07 incident (docs/operations.md), where a missing secret stopped a container from being created.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..api.logs import event
from .checklog import CheckRecord, claim_rows, cleaned_hmac, message_hmac
from .writer import CheckLogWriter, postgres_connector

log = logging.getLogger("verifact.store")

__all__ = ["CheckLog", "CheckRecord", "claim_rows", "message_hmac", "open_check_log"]


@dataclass
class CheckLog:
    writer: CheckLogWriter
    hmac_key: bytes
    hmac_key_id: int
    connect: Callable[[], object] | None = field(default=None, repr=False)   # also used by the feedback store

    def hmac(self, cleaned: str) -> bytes:
        """message_hmac of a message whose clean_text() is ``cleaned``."""
        return cleaned_hmac(self.hmac_key, cleaned)


def _read_secret(path: Path) -> bytes | None:
    try:
        value = path.read_bytes().strip()
    except OSError:                       # missing, or not readable by this user
        return None
    return value or None


def open_check_log(cfg: dict, connect=None) -> CheckLog | None:
    """The check log, or None (logged) when it is disabled or its secret files are missing.

    connect: a function returning a DB-API-like connection; tests pass a fake one. Default: psycopg."""
    if not cfg.get("enabled", True):
        event(log, "checklog_off", reason="disabled in the config")
        return None
    folder = Path(cfg["secrets_dir"])
    password, key = _read_secret(folder / "db_password"), _read_secret(folder / "checklog_hmac_key")
    if password is None or key is None:
        missing = [name for name, value in (("db_password", password), ("checklog_hmac_key", key)) if value is None]
        event(log, "checklog_off", reason=f"no readable {' or '.join(missing)} in the secrets directory")
        return None
    connect = connect or postgres_connector(cfg, folder / "db_password")
    writer = CheckLogWriter(connect, queue_size=int(cfg["queue_size"]), backoff_s=float(cfg["backoff_s"]),
                            idle_ping_s=float(cfg["idle_ping_s"]),
                            summary_interval_s=float(cfg["summary_interval_s"]))
    return CheckLog(writer, key, int(cfg["hmac_key_id"]), connect)
