"""The check-log writer (M4): a background thread that writes records to Postgres, and never slows the API.

``/verify`` only calls ``submit``, which puts the record on a bounded queue and returns at once (no I/O,
no lock held while waiting). One daemon thread takes records off the queue and writes each one in its own
transaction. The rules, all in favour of the API:

* Queue full: the record is dropped and counted ("queue_full"). Nothing ever waits for the database.
* Database down, slow (statement_timeout 2 s on the role) or refusing: the record is dropped and counted
  ("write_failed"), the connection is closed, and the writer backs off for ``backoff_s`` seconds. Records
  that arrive while it backs off are dropped at once ("db_down"), so a database that is down never gets
  a connection storm and the queue never fills with records that can't be written.
* After the back-off, the next record (or an idle ping) tries to connect again.

The writer logs a line when its state changes (ok / down), and a summary of the counters every
``summary_interval_s``. ``/health`` shows its state and the dropped count; the HTTP status of /health
never depends on it (the database is optional for the site).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ..api.logs import event
from .checklog import INSERT_CHECK, INSERT_CLAIM, CheckRecord

log = logging.getLogger("verifact.store")

_STOP = object()


class CheckLogWriter:
    def __init__(self, connect: Callable[[], object], *, queue_size: int = 1000, backoff_s: float = 30.0,
                 idle_ping_s: float = 60.0, summary_interval_s: float = 3600.0, clock=time.monotonic):
        self._connect = connect
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.backoff_s, self.idle_ping_s, self.summary_interval_s = backoff_s, idle_ping_s, summary_interval_s
        self._clock = clock
        self._conn = None
        self._retry_at = 0.0
        self._thread: threading.Thread | None = None
        self.state = "starting"                    # starting | ok | down
        self.written = 0
        self.dropped = {"queue_full": 0, "db_down": 0, "write_failed": 0}
        self._last_summary = clock()

    # ---- called by the API ------------------------------------------------------------------------

    def submit(self, record: CheckRecord) -> bool:
        """Queue a record; never blocks. False (and counted) if it was dropped."""
        try:
            self._queue.put_nowait(record)
            return True
        except queue.Full:
            self.dropped["queue_full"] += 1
            return False

    @property
    def dropped_total(self) -> int:
        return sum(self.dropped.values())

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="verifact-checklog", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Ask the thread to finish what is queued and stop; give up after ``timeout`` (it is a daemon)."""
        if self._thread is None:
            return
        try:
            self._queue.put(_STOP, timeout=timeout)
        except queue.Full:
            pass
        self._thread.join(timeout)

    # ---- the thread -------------------------------------------------------------------------------

    def _run(self) -> None:
        self._attempt(None)                        # connect at start, so /health knows early
        while True:
            wait = self.idle_ping_s
            if self.state == "down":
                wait = max(0.05, min(wait, self._retry_at - self._clock()))
            try:
                item = self._queue.get(timeout=wait)
            except queue.Empty:
                item = None                        # idle: ping, or retry after the back-off
            if item is _STOP:
                break
            self._attempt(item)
            self._maybe_summary()
        self._close()

    def _attempt(self, record: CheckRecord | None) -> None:
        if self.state == "down" and self._clock() < self._retry_at:
            if record is not None:
                self.dropped["db_down"] += 1
            return
        try:
            if self._conn is None:
                self._conn = self._connect()
            if record is None:
                self._conn.execute("SELECT 1")
            else:
                self._write(record)
                self.written += 1
            self._set_state("ok")
        except Exception as error:  # noqa: BLE001 - any database error: drop, back off, never raise
            if record is not None:
                self.dropped["write_failed"] += 1
            self._close()
            self._retry_at = self._clock() + self.backoff_s
            self._set_state("down", error=type(error).__name__)

    def _write(self, record: CheckRecord) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cursor:
                cursor.execute(INSERT_CHECK, record.check_params())
                claims = record.claim_params()
                if claims:
                    cursor.executemany(INSERT_CLAIM, claims)

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None

    def _set_state(self, state: str, error: str | None = None) -> None:
        if state == self.state:
            return
        self.state = state
        if state == "ok":
            event(log, "checklog_database_ok")
        else:
            event(log, "checklog_database_down", logging.WARNING, error=error, seconds=self.backoff_s)

    def _maybe_summary(self) -> None:
        now = self._clock()
        if now - self._last_summary >= self.summary_interval_s:
            self._last_summary = now
            event(log, "checklog_summary", written=self.written, dropped=self.dropped_total,
                  database=self.state)


def postgres_connector(cfg: dict, password_file: Path) -> Callable[[], object]:
    """A function that opens one autocommit psycopg connection as the API's role (verifact_app).

    The password file is read on every connect, not once: rotating the password is "replace the file, then
    deploy.sh reload" (which sets the role's new password), and the API picks it up at its next connect."""

    def connect():
        import psycopg  # only when a database is configured: tests and the laptop don't need it

        password = password_file.read_text(encoding="utf-8").strip()
        return psycopg.connect(host=cfg["host"], port=int(cfg["port"]), dbname=cfg["dbname"], user=cfg["user"],
                               password=password, connect_timeout=int(cfg["connect_timeout_s"]),
                               application_name="verifact-api", autocommit=True)

    return connect
