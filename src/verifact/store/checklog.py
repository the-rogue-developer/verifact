"""The check log (M4): what the API records about each /verify request, and the SQL that writes it.

A record holds no message text, no claim text, no IP address and no Telegram id. The message appears only
as ``message_hmac``: HMAC-SHA256 with a key file that only the API can read, over ``clean_text(message)``
(the same normalisation as the verdict cache key, so the same message always gets the same value).

Why an HMAC and not a plain SHA-256: forwarded messages are short and predictable ("X has died"). Anyone
holding a plain hash could confirm a guess by hashing the guess. The HMAC can only be recomputed with the
key, which never leaves the server. It still lets the owner count repeats of the same message.

The record is a frozen dataclass with a fixed list of fields; the SQL names every column explicitly
(tests/test_store.py checks both), so a field that could carry user text can't slip in by accident.
"""

from __future__ import annotations

import hashlib
import hmac
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from ..preprocess.clean import clean_text

CHANNELS = ("web", "bot", "api")

CHECK_COLUMNS = ("created_at", "request_id", "channel", "status", "message_hmac", "hmac_key_id", "language",
                 "verdict", "n_claims", "cache_hit", "latency_ms", "model_key", "verifier_sha256", "git_sha")
CLAIM_COLUMNS = ("request_id", "position", "label", "confidence", "best_evidence_id", "evidence_ids")


def _insert(table: str, columns: tuple[str, ...]) -> str:
    return f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))})"


INSERT_CHECK = _insert("checks", CHECK_COLUMNS)
INSERT_CLAIM = _insert("check_claims", CLAIM_COLUMNS)


@dataclass(frozen=True)
class ClaimRow:
    position: int
    label: str
    confidence: float | None
    best_evidence_id: str | None
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckRecord:
    created_at: datetime                 # timezone-aware
    request_id: str                      # 32 hex characters (the X-Request-ID)
    channel: str                         # one of CHANNELS
    status: int                          # HTTP status of the answer
    message_hmac: bytes | None = None
    hmac_key_id: int | None = None
    language: str | None = None
    verdict: str | None = None
    n_claims: int | None = None
    cache_hit: bool | None = None
    latency_ms: int | None = None
    model_key: str | None = None
    verifier_sha256: str | None = None
    git_sha: str | None = None
    claims: tuple[ClaimRow, ...] = field(default=())

    def __post_init__(self):
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, not {self.channel!r}")
        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        uuid.UUID(hex=self.request_id)          # raises on anything but a UUID

    def check_params(self) -> tuple:
        values = {name: getattr(self, name) for name in CHECK_COLUMNS}
        values["request_id"] = uuid.UUID(hex=self.request_id)
        return tuple(values[name] for name in CHECK_COLUMNS)

    def claim_params(self) -> list[tuple]:
        request_id = uuid.UUID(hex=self.request_id)
        return [(request_id, c.position, c.label, c.confidence, c.best_evidence_id, list(c.evidence_ids))
                for c in self.claims]


def message_hmac(key: bytes, text: str) -> bytes:
    """HMAC-SHA256(key, clean_text(text)): 32 bytes. Equal for messages that clean to the same text."""
    return cleaned_hmac(key, clean_text(text))


def cleaned_hmac(key: bytes, cleaned: str) -> bytes:
    """The same, for text that is already clean_text's output (the API has it, so it doesn't clean twice)."""
    return hmac.new(key, cleaned.encode("utf-8"), hashlib.sha256).digest()


def claim_rows(result: dict) -> tuple[ClaimRow, ...]:
    """The claims of a /verify response body, without their text: labels, confidences, passage ids."""
    rows = []
    for position, claim in enumerate(result.get("claims", [])):
        evidence_ids = tuple(str(item["passage_id"]) for item in claim.get("evidence", []))
        rows.append(ClaimRow(position, claim["label"], claim.get("confidence"), claim.get("best_evidence_id"),
                             evidence_ids))
    return tuple(rows)
