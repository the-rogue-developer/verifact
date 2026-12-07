"""Feedback on checks (M4, PR B): the record, its SQL, the pending checks that can be rated, and the saver.

How a vote travels:

  /verify  ──> check_id = 128 random bits (base64url), new on every answer, cache hits included
           ──> PendingChecks: check_id -> {claims, labels, verdict, ...} in Redis for 24 h (no evidence text)
  /feedback {check_id, rating, reason?, comment?}
           ──> look the check up (unknown or older than 24 h: 404)
           ──> scrub the claims and the comment (verifact.privacy.scrub)
           ──> FeedbackStore.save: one transaction, upsert feedback + insert its claims; 503 if it fails

Why the vote is written at once and not through the check log's background queue: the user is told
"saved" or "can't be saved right now", so the answer must be true. Feedback is rare and rate-limited,
so waiting for the database (at most a connect timeout or the role's 2 s statement_timeout) is fine.

The client never sends claim text: /feedback takes only the check_id, and the claims come from the
server's own copy. So nobody can store arbitrary text through a "rating".

The SQL needs only the grants of migration 0002: INSERT on the listed columns, UPDATE on rating, reason,
comment and updated_at, SELECT on check_id (the conflict target). New values are passed as parameters
instead of EXCLUDED.<column>, which would need SELECT on that column too.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from ..api.logs import event
from ..privacy.scrub import scrub
from .checklog import CHANNELS

log = logging.getLogger("verifact.store")

RATINGS = ("up", "down")
REASONS = ("wrong_verdict", "claim_wrong", "evidence_not_relevant", "claims_split_wrong", "outdated", "other")
CHECK_ID = re.compile(r"^[A-Za-z0-9_-]{22}$")       # secrets.token_urlsafe(16)

FEEDBACK_COLUMNS = ("check_id", "request_id", "channel", "rating", "reason", "comment", "language", "verdict",
                    "model_key", "message_hmac", "hmac_key_id", "claims_scrubbed")
FEEDBACK_CLAIM_COLUMNS = ("check_id", "position", "claim", "label", "confidence", "evidence_ids")

_VALUES = ", ".join("%s::jsonb" if name == "claims_scrubbed" else "%s" for name in FEEDBACK_COLUMNS)
UPSERT_FEEDBACK = (f"INSERT INTO feedback ({', '.join(FEEDBACK_COLUMNS)}) VALUES ({_VALUES}) "
                   "ON CONFLICT (check_id) DO UPDATE SET rating = %s, reason = %s, comment = %s, updated_at = now()")
INSERT_FEEDBACK_CLAIM = (f"INSERT INTO feedback_claims ({', '.join(FEEDBACK_CLAIM_COLUMNS)}) "
                         f"VALUES ({', '.join(['%s'] * len(FEEDBACK_CLAIM_COLUMNS))}) ON CONFLICT DO NOTHING")


def new_check_id() -> str:
    return secrets.token_urlsafe(16)


# ---- the pending check (what /verify keeps so the check can be rated) -------------------------------------

def pending_entry(*, request_id: str, channel: str, result: dict, model_key: str | None,
                  message_hmac: bytes | None, hmac_key_id: int | None) -> dict:
    """What the server keeps for 24 h so that the check can be rated: the claims and their labels and
    passage ids (no evidence text), the verdict and the versions. JSON-serialisable for Redis."""
    claims = [{"claim": c.get("claim") or "", "label": c.get("label"), "confidence": c.get("confidence"),
               "evidence_ids": [str(e["passage_id"]) for e in c.get("evidence") or []]}
              for c in result.get("claims") or []]
    return {"request_id": request_id, "channel": channel, "language": result.get("language"),
            "verdict": result.get("verdict"), "model_key": model_key,
            "message_hmac": message_hmac.hex() if message_hmac else None, "hmac_key_id": hmac_key_id,
            "claims": claims}


class PendingChecks:
    """check_id -> pending_entry, in the verdict cache's store (Redis when REDIS_URL is set) with its own TTL.

    `cache` is a verifact.api.cache MemoryCache or RedisCache: a Redis failure is a miss, so a vote on a
    check whose entry couldn't be stored or read gets "too old to rate", never an error page."""

    PREFIX = "verifact:check:v1:"

    def __init__(self, cache):
        self.cache = cache

    def put(self, check_id: str, entry: dict) -> None:
        self.cache.set(self.PREFIX + check_id, entry)

    def get(self, check_id: str) -> dict | None:
        if not CHECK_ID.match(check_id or ""):
            return None
        return self.cache.get(self.PREFIX + check_id)


# ---- the stored record ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FeedbackClaim:
    position: int
    claim: str | None          # scrubbed
    label: str
    confidence: float | None
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeedbackRecord:
    check_id: str
    request_id: str
    channel: str
    rating: str
    reason: str | None = None
    comment: str | None = None                       # scrubbed
    language: str | None = None
    verdict: str | None = None
    model_key: str | None = None
    message_hmac: bytes | None = None
    hmac_key_id: int | None = None
    claims_scrubbed: dict = field(default_factory=dict)
    claims: tuple[FeedbackClaim, ...] = ()

    def __post_init__(self):
        if not CHECK_ID.match(self.check_id):
            raise ValueError("check_id is not a check token")
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}")
        if self.rating not in RATINGS:
            raise ValueError(f"rating must be one of {RATINGS}")
        if self.reason is not None and self.reason not in REASONS:
            raise ValueError(f"reason must be one of {REASONS}")
        uuid.UUID(hex=self.request_id)

    def feedback_params(self) -> tuple:
        values = {name: getattr(self, name) for name in FEEDBACK_COLUMNS}
        values["request_id"] = uuid.UUID(hex=self.request_id)
        values["claims_scrubbed"] = json.dumps(self.claims_scrubbed, sort_keys=True)
        return tuple(values[name] for name in FEEDBACK_COLUMNS) + (self.rating, self.reason, self.comment)

    def claim_params(self) -> list[tuple]:
        return [(self.check_id, c.position, c.claim, c.label, c.confidence, list(c.evidence_ids))
                for c in self.claims]


def build_record(check_id: str, pending: dict, rating: str, reason: str | None,
                 comment: str | None) -> tuple[FeedbackRecord, dict]:
    """The record to store, with the claims and the comment scrubbed. Also returns what was removed from
    the comment (counts by kind, for the log line; the comment's placeholders show it to a reviewer)."""
    removed: dict[str, int] = {}
    claims = []
    for position, item in enumerate(pending.get("claims") or []):
        cleaned = scrub(item.get("claim"))
        for kind, n in cleaned.counts.items():
            removed[kind] = removed.get(kind, 0) + n
        claims.append(FeedbackClaim(position, cleaned.text, str(item.get("label")), item.get("confidence"),
                                    tuple(item.get("evidence_ids") or ())))
    comment_result = scrub(comment.strip()) if comment and comment.strip() else None
    hmac_hex = pending.get("message_hmac")
    record = FeedbackRecord(
        check_id=check_id, request_id=pending["request_id"], channel=pending["channel"], rating=rating,
        reason=reason, comment=comment_result.text if comment_result else None,
        language=pending.get("language"), verdict=pending.get("verdict"), model_key=pending.get("model_key"),
        message_hmac=bytes.fromhex(hmac_hex) if hmac_hex else None, hmac_key_id=pending.get("hmac_key_id"),
        claims_scrubbed=removed, claims=tuple(claims))
    return record, (comment_result.counts if comment_result else {})


# ---- writing it -------------------------------------------------------------------------------------------

class FeedbackStore:
    """Saves one vote at a time, synchronously (call it in a worker thread: asyncio.to_thread).

    One connection, opened on first use and kept. A write that fails on a kept connection (the database
    restarted, say) is tried once more on a new one: the statements are idempotent (an upsert, and
    DO NOTHING for the claims), so a retry can't store a vote twice. After a failure to connect, votes are
    refused at once for ``backoff_s`` seconds instead of each waiting for the connect timeout."""

    def __init__(self, connect: Callable[[], object], *, backoff_s: float = 30.0, lock_timeout_s: float = 5.0,
                 clock=time.monotonic):
        self._connect, self.backoff_s, self.lock_timeout_s, self._clock = connect, backoff_s, lock_timeout_s, clock
        self._conn = None
        self._retry_at = 0.0
        self._lock = threading.Lock()
        self.saved = 0
        self.failed = 0

    def save(self, record: FeedbackRecord) -> bool:
        """True when the vote is in the database."""
        if not self._lock.acquire(timeout=self.lock_timeout_s):    # another vote is stuck on a slow database
            self.failed += 1
            return False
        try:
            for attempt in (1, 2):
                reused = self._conn is not None
                if not reused:
                    if self._clock() < self._retry_at:
                        break
                    try:
                        self._conn = self._connect()
                    except Exception as error:  # noqa: BLE001 - logged by type only
                        self._retry_at = self._clock() + self.backoff_s
                        event(log, "feedback_database_down", logging.WARNING, error=type(error).__name__)
                        break
                try:
                    self._write(record)
                    self.saved += 1
                    return True
                except Exception as error:  # noqa: BLE001
                    self._close()
                    event(log, "feedback_write_failed", logging.WARNING, error=type(error).__name__,
                          attempt=attempt)
                    if not reused:
                        break                 # a fresh connection failed too: don't hammer the database
            self.failed += 1
            return False
        finally:
            self._lock.release()

    def _write(self, record: FeedbackRecord) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cursor:
                cursor.execute(UPSERT_FEEDBACK, record.feedback_params())
                if record.claims:
                    cursor.executemany(INSERT_FEEDBACK_CLAIM, record.claim_params())

    def _close(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:  # noqa: BLE001
            pass
        self._conn = None
