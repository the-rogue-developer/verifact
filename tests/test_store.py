"""The check log (M4): records without text, the HMAC, channels, and a writer that never slows the API.

Offline: the database is a fake connection. tests/test_deploy_compose.py runs the real writer against a real
Postgres in CI."""

from __future__ import annotations

import contextlib
import dataclasses
import time
import uuid
from datetime import datetime, timezone

import pytest

from verifact.api.limits import API_KEY, Client, channel_of, hash_key, identify, parse_key_hashes
from verifact.labels import REFUTES, SUPPORTS
from verifact.store import CheckLog, open_check_log
from verifact.store.checklog import (
    CHECK_COLUMNS,
    CLAIM_COLUMNS,
    INSERT_CHECK,
    INSERT_CLAIM,
    CheckRecord,
    ClaimRow,
    claim_rows,
    message_hmac,
)
from verifact.store.writer import CheckLogWriter

SECRET_TEXT = "Zorblax Quintavius moved the capital of Bihar to Ranchi in 1612."
KEY = b"k" * 43


class FakeDB:
    """Stands in for Postgres. fail: connecting raises. delay: every statement takes this long."""

    def __init__(self, fail: bool = False, delay: float = 0.0):
        self.fail, self.delay = fail, delay
        self.connects, self.statements, self.committed = 0, [], []

    def connect(self):
        self.connects += 1
        if self.fail:
            raise ConnectionError("database is down")
        return FakeConnection(self)


class FakeConnection:
    def __init__(self, db: FakeDB):
        self.db, self.pending, self.closed = db, [], False

    def _run(self, sql, params):
        if self.db.fail:
            raise ConnectionError("connection lost")
        if self.db.delay:
            time.sleep(self.db.delay)
        self.pending.append((sql, params))

    def execute(self, sql, params=None):
        self._run(sql, params)

    @contextlib.contextmanager
    def transaction(self):
        self.pending = []
        yield
        self.db.committed.append(self.pending)

    @contextlib.contextmanager
    def cursor(self):
        connection = self

        class Cursor:
            def execute(self, sql, params=None):
                connection._run(sql, params)

            def executemany(self, sql, rows):
                for row in rows:
                    connection._run(sql, row)

        yield Cursor()

    def close(self):
        self.closed = True


def record(**changes) -> CheckRecord:
    values = dict(created_at=datetime.now(timezone.utc), request_id=uuid.uuid4().hex, channel="web", status=200,
                  message_hmac=message_hmac(KEY, SECRET_TEXT), hmac_key_id=1, language="en", verdict="FALSE",
                  n_claims=1, cache_hit=False, latency_ms=8000, model_key="0123456789abcdef",
                  verifier_sha256="d04da90d", git_sha="abc",
                  claims=(ClaimRow(0, REFUTES, 0.97, "p1", ("p1", "p2")),))
    values.update(changes)
    return CheckRecord(**values)


# ---- the record -----------------------------------------------------------------------------------

def test_a_record_has_a_fixed_list_of_fields_and_no_text_field():
    fields = {f.name for f in dataclasses.fields(CheckRecord)}
    assert fields == set(CHECK_COLUMNS) | {"claims"}
    assert {f.name for f in dataclasses.fields(ClaimRow)} == {"position", "label", "confidence",
                                                               "best_evidence_id", "evidence_ids"}
    for forbidden in ("text", "message", "claim", "comment", "ip", "client_ip", "user", "chat_id"):
        assert forbidden not in fields | set(CLAIM_COLUMNS)
    assert SECRET_TEXT not in repr(record()) and SECRET_TEXT.encode() not in repr(record()).encode()


def test_the_sql_names_every_column_explicitly():
    # Explicit column lists: an older API keeps working when a later migration adds a nullable column.
    assert INSERT_CHECK == f"INSERT INTO checks ({', '.join(CHECK_COLUMNS)}) VALUES ({', '.join(['%s'] * 14)})"
    assert INSERT_CLAIM.startswith("INSERT INTO check_claims (request_id, position, label, confidence, ")
    rec = record()
    assert len(rec.check_params()) == len(CHECK_COLUMNS)
    assert rec.claim_params() == [(uuid.UUID(hex=rec.request_id), 0, REFUTES, 0.97, "p1", ["p1", "p2"])]


def test_bad_records_are_refused():
    with pytest.raises(ValueError):
        record(channel="telegram")
    with pytest.raises(ValueError):
        record(created_at=datetime.now())                  # naive time
    with pytest.raises(ValueError):
        record(request_id="not-a-uuid")


def test_claim_rows_keep_labels_and_passage_ids_but_not_the_claim_text():
    result = {"claims": [{"claim": SECRET_TEXT, "label": SUPPORTS, "confidence": 0.8, "best_evidence_id": "p9",
                          "evidence": [{"passage_id": "p9", "text": "evidence text"}, {"passage_id": 7}]}]}
    rows = claim_rows(result)
    assert rows == (ClaimRow(0, SUPPORTS, 0.8, "p9", ("p9", "7")),)
    assert SECRET_TEXT not in repr(rows) and "evidence text" not in repr(rows)


def test_message_hmac_needs_the_key_and_matches_the_cache_normalisation():
    digest = message_hmac(KEY, SECRET_TEXT)
    assert len(digest) == 32
    assert digest == message_hmac(KEY, "  " + SECRET_TEXT + "  ")          # same clean_text, same value
    assert digest != message_hmac(b"another key", SECRET_TEXT)             # can't be recomputed without it
    import hashlib
    assert digest != hashlib.sha256(SECRET_TEXT.encode()).digest()         # not a plain hash


# ---- channels and named keys ----------------------------------------------------------------------------

def test_named_and_plain_key_hashes():
    bot, other = hash_key("bot-key"), hash_key("load-test-key")
    keys = parse_key_hashes(f"{other}, bot={bot}")
    assert keys == [(None, other), ("bot", bot)]
    assert identify("bot-key", None, keys) == Client(API_KEY, f"key:{bot[:12]}", "bot")
    assert identify("load-test-key", None, keys).name is None
    for bad in ("bot=raw-key", f"Bad Name={bot}", f"={bot}x"):
        with pytest.raises(ValueError):
            parse_key_hashes(bad)


@pytest.mark.parametrize("key, header, channel", [
    ("bot-key", None, "bot"), ("load-test-key", None, "api"), ("load-test-key", "web", "api"),
    (None, "web", "web"), (None, " WEB ", "web"), (None, None, "api"), (None, "telegram", "api"),
])
def test_channel_of(key, header, channel):
    keys = parse_key_hashes(f"bot={hash_key('bot-key')},{hash_key('load-test-key')}")
    assert channel_of(identify(key, "203.0.113.5", keys), header) == channel


# ---- opening the check log ------------------------------------------------------------------------------

def store_cfg(folder, **changes) -> dict:
    cfg = {"enabled": True, "secrets_dir": str(folder), "host": "postgres", "port": 5432, "dbname": "verifact",
           "user": "verifact_app", "connect_timeout_s": 3, "queue_size": 1000, "backoff_s": 30,
           "idle_ping_s": 60, "summary_interval_s": 3600, "hmac_key_id": 1}
    cfg.update(changes)
    return cfg


def write_secrets(folder, password: str | None = "pw", key: str | None = "hmac-key") -> None:
    folder.mkdir(exist_ok=True)
    if password is not None:
        (folder / "db_password").write_text(password + "\n", encoding="utf-8")
    if key is not None:
        (folder / "checklog_hmac_key").write_text(key + "\n", encoding="utf-8")


@pytest.mark.parametrize("password, key", [(None, "k"), ("pw", None), ("", "k"), (None, None)])
def test_missing_or_empty_secret_files_turn_the_check_log_off(tmp_path, password, key):
    write_secrets(tmp_path / "s", password, key)
    assert open_check_log(store_cfg(tmp_path / "s"), FakeDB().connect) is None


def test_no_secrets_directory_or_disabled_means_off(tmp_path):
    assert open_check_log(store_cfg(tmp_path / "absent"), FakeDB().connect) is None
    write_secrets(tmp_path / "s")
    assert open_check_log(store_cfg(tmp_path / "s", enabled=False), FakeDB().connect) is None


def test_the_key_file_is_the_hmac_key(tmp_path):
    write_secrets(tmp_path / "s", key="the-key")
    check_log = open_check_log(store_cfg(tmp_path / "s", hmac_key_id=3), FakeDB().connect)
    assert isinstance(check_log, CheckLog) and check_log.hmac_key_id == 3
    from verifact.preprocess.clean import clean_text
    # trailing newline stripped from the key; the API passes text it has already cleaned
    assert check_log.hmac(clean_text(SECRET_TEXT)) == message_hmac(b"the-key", SECRET_TEXT)


# ---- the writer (synchronous: _attempt, with a fake clock) ---------------------------------------------

def make_writer(db: FakeDB, clock, **kwargs) -> CheckLogWriter:
    return CheckLogWriter(db.connect, clock=lambda: clock[0], backoff_s=30, **kwargs)


def test_a_record_is_written_in_one_transaction():
    db, clock = FakeDB(), [0.0]
    writer = make_writer(db, clock)
    writer._attempt(record())
    assert writer.state == "ok" and writer.written == 1
    (statements,) = db.committed
    assert [sql for sql, _ in statements] == [INSERT_CHECK, INSERT_CLAIM]


def test_a_down_database_backs_off_and_drops_instead_of_reconnecting():
    db, clock = FakeDB(fail=True), [0.0]
    writer = make_writer(db, clock)
    writer._attempt(record())
    assert writer.state == "down" and writer.dropped["write_failed"] == 1 and db.connects == 1
    for _ in range(50):                                   # a burst while it is down: no connection storm
        writer._attempt(record())
    assert db.connects == 1 and writer.dropped["db_down"] == 50
    db.fail, clock[0] = False, 31.0                       # back after the back-off
    writer._attempt(record())
    assert writer.state == "ok" and writer.written == 1 and db.connects == 2
    assert writer.dropped_total == 51


def test_a_lost_connection_is_closed_and_reopened_later():
    db, clock = FakeDB(), [0.0]
    writer = make_writer(db, clock)
    writer._attempt(None)                                 # the start-up ping
    connection = writer._conn
    db.fail = True
    writer._attempt(record())
    assert connection.closed and writer._conn is None and writer.state == "down"
    db.fail, clock[0] = False, 30.0
    writer._attempt(None)                                 # an idle ping after the back-off reconnects
    assert writer.state == "ok" and db.connects == 2


def test_a_full_queue_drops_and_counts_without_waiting():
    writer = CheckLogWriter(FakeDB().connect, queue_size=2)        # not started: nothing takes records off
    began = time.perf_counter()
    results = [writer.submit(record()) for _ in range(5)]
    assert time.perf_counter() - began < 0.1
    assert results == [True, True, False, False, False] and writer.dropped["queue_full"] == 3


# ---- the writer thread, for real -------------------------------------------------------------------------

def wait_for(condition, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_the_thread_writes_queued_records_and_stops():
    db = FakeDB()
    writer = CheckLogWriter(db.connect)
    writer.start()
    for _ in range(3):
        writer.submit(record())
    assert wait_for(lambda: writer.written == 3)
    assert writer.state == "ok"
    writer.stop()
    assert not writer._thread.is_alive()


def test_a_slow_database_never_delays_submit():
    db = FakeDB(delay=0.5)                                # every statement takes 0.5 s
    writer = CheckLogWriter(db.connect, queue_size=1000)
    writer.start()
    began = time.perf_counter()
    for _ in range(100):
        writer.submit(record())
    assert time.perf_counter() - began < 0.1             # microseconds each; the writer is far behind
    writer.stop(timeout=0.1)
