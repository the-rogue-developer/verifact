"""Feedback on checks (M4, PR B): the record and its scrubbing, the saver, the pending checks, and the API's
/verify check_id and POST /feedback. Offline: the database is tests/test_store.py's fake connection;
tests/test_deploy_compose.py runs the same code against a real Postgres and checks the grants there."""

from __future__ import annotations

import io
import json
import logging
import uuid

import pytest

pytest.importorskip("fastapi")

from tests import test_api  # noqa: E402
from tests.test_api import checklog_app as _checklog_app  # noqa: E402
from tests.test_api import start  # noqa: E402
from tests.test_store import FakeDB, wait_for  # noqa: E402
from verifact.api.cache import MemoryCache  # noqa: E402
from verifact.api.limits import hash_key  # noqa: E402
from verifact.api.logs import configure_logging  # noqa: E402
from verifact.api.schemas import COMMENT_MAX_CHARS, FeedbackRequest  # noqa: E402
from verifact.labels import REFUTES  # noqa: E402
from verifact.store.feedback import (  # noqa: E402
    FEEDBACK_CLAIM_COLUMNS,
    FEEDBACK_COLUMNS,
    INSERT_FEEDBACK_CLAIM,
    REASONS,
    UPSERT_FEEDBACK,
    FeedbackRecord,
    FeedbackStore,
    PendingChecks,
    build_record,
    new_check_id,
    pending_entry,
)

config = test_api.config          # the serving-config fixture, shared with tests/test_api.py

PHONE_TEXT = "Call 9876543210 now: Zorblax Quintavius moved the capital of Bihar to Ranchi in 1612."
COMMENT = "Wrong! Ask me on +91 98765 43210 or z.q@example.com, Aadhaar irrelevant."


def pending(**changes) -> dict:
    result = {"verdict": "FALSE", "language": "en",
              "claims": [{"claim": PHONE_TEXT, "label": REFUTES, "confidence": 0.97,
                          "evidence": [{"passage_id": "p1", "text": "evidence text is not kept"}]}]}
    entry = pending_entry(request_id=uuid.uuid4().hex, channel="web", result=result, model_key="0123456789abcdef",
                          message_hmac=b"\x01" * 32, hmac_key_id=1)
    entry.update(changes)
    return entry


def upserts(db) -> list[dict]:
    return [dict(zip(FEEDBACK_COLUMNS + ("set_rating", "set_reason", "set_comment"), params))
            for statements in db.committed for sql, params in statements if sql == UPSERT_FEEDBACK]


def claim_inserts(db) -> list[dict]:
    return [dict(zip(FEEDBACK_CLAIM_COLUMNS, params))
            for statements in db.committed for sql, params in statements if sql == INSERT_FEEDBACK_CLAIM]


# ---- the record ---------------------------------------------------------------------------------------------

def test_the_pending_entry_keeps_no_evidence_text():
    entry = pending()
    assert entry["claims"] == [{"claim": PHONE_TEXT, "label": REFUTES, "confidence": 0.97, "evidence_ids": ["p1"]}]
    assert "evidence text" not in json.dumps(entry)
    assert entry["message_hmac"] == "01" * 32


def test_the_record_is_scrubbed_and_its_params_match_the_columns():
    check_id = new_check_id()
    record, comment_removed = build_record(check_id, pending(), "down", "wrong_verdict", COMMENT)
    assert record.claims[0].claim == "Call [PHONE] now: Zorblax Quintavius moved the capital of Bihar to Ranchi in 1612."
    assert record.comment == "Wrong! Ask me on [PHONE] or [EMAIL], Aadhaar irrelevant."
    assert record.claims_scrubbed == {"phone": 1} and comment_removed == {"phone": 1, "email": 1}
    params = record.feedback_params()
    assert len(params) == len(FEEDBACK_COLUMNS) + 3 == UPSERT_FEEDBACK.count("%s")
    assert params[-3:] == ("down", "wrong_verdict", record.comment)
    assert json.loads(params[FEEDBACK_COLUMNS.index("claims_scrubbed")]) == {"phone": 1}
    assert record.claim_params() == [(check_id, 0, record.claims[0].claim, REFUTES, 0.97, ["p1"])]
    assert "9876543210" not in repr(params) + repr(record.claim_params())


def test_an_empty_comment_is_stored_as_null():
    record, _ = build_record(new_check_id(), pending(), "up", None, "   ")
    assert record.comment is None


@pytest.mark.parametrize("changes", [{"rating": "meh"}, {"reason": "because"}, {"check_id": "short"},
                                     {"channel": "email"}, {"request_id": "not-a-uuid"}])
def test_the_record_refuses_values_outside_its_lists(changes):
    values = dict(check_id=new_check_id(), request_id=uuid.uuid4().hex, channel="web", rating="up")
    values.update(changes)
    with pytest.raises(ValueError):
        FeedbackRecord(**values)


def test_the_api_schema_and_the_record_share_the_reasons():
    assert FeedbackRequest.model_fields["reason"].annotation.__args__[0].__args__ == REASONS


# ---- the pending checks -------------------------------------------------------------------------------------

def test_pending_checks_expire_and_refuse_odd_ids():
    now = [0.0]
    checks = PendingChecks(MemoryCache(max_entries=10, ttl_s=86400, clock=lambda: now[0]))
    check_id = new_check_id()
    checks.put(check_id, pending())
    assert checks.get(check_id)["verdict"] == "FALSE"
    assert checks.get("../../etc/passwd") is None and checks.get("") is None
    now[0] = 86401
    assert checks.get(check_id) is None


def test_check_ids_are_new_and_unguessable():
    ids = {new_check_id() for _ in range(1000)}
    assert len(ids) == 1000 and all(len(i) == 22 for i in ids)


# ---- the saver ----------------------------------------------------------------------------------------------

def record_for_test(**changes):
    return build_record(new_check_id(), pending(**changes), "down", "claim_wrong", COMMENT)[0]


def test_a_vote_is_one_transaction_with_its_claims():
    db = FakeDB()
    store = FeedbackStore(db.connect)
    assert store.save(record_for_test())
    assert len(db.committed) == 1
    assert [sql for sql, _ in db.committed[0]] == [UPSERT_FEEDBACK, INSERT_FEEDBACK_CLAIM]
    assert store.save(record_for_test()) and db.connects == 1          # the connection is kept


def test_a_database_that_is_down_is_not_asked_again_during_the_backoff():
    db, now = FakeDB(fail=True), [0.0]
    store = FeedbackStore(db.connect, backoff_s=30, clock=lambda: now[0])
    assert not store.save(record_for_test())
    assert not store.save(record_for_test())
    assert db.connects == 1                                             # the second vote was refused at once
    db.fail, now[0] = False, 31
    assert store.save(record_for_test()) and db.connects == 2
    assert (store.saved, store.failed) == (1, 2)


def test_a_broken_kept_connection_is_replaced_once():
    db = FakeDB()
    store = FeedbackStore(db.connect)
    assert store.save(record_for_test())
    store._conn.db = FakeDB(fail=True)                                 # the database restarted under it
    assert store.save(record_for_test())
    assert db.connects == 2 and len(db.committed) == 2


# ---- the API ------------------------------------------------------------------------------------------------

def feedback_app(config, tmp_path, db, env=None, **changes):
    return _checklog_app(config, tmp_path, db, env=env, **changes)


def test_verify_returns_a_new_check_id_on_every_answer(config, tmp_path):
    client = start(feedback_app(config, tmp_path, FakeDB()))
    first = client.post("/verify", json={"text": PHONE_TEXT}).json()
    second = client.post("/verify", json={"text": PHONE_TEXT}).json()
    assert second["cached"] is True
    assert len(first["check_id"]) == 22 and first["check_id"] != second["check_id"]


def test_without_the_check_log_there_is_no_check_id_and_no_feedback(config):
    from tests.test_api import make_client
    app, _ = make_client(config())
    client = start(app)
    assert client.post("/verify", json={"text": PHONE_TEXT}).json()["check_id"] is None
    response = client.post("/feedback", json={"check_id": new_check_id(), "rating": "up"})
    assert response.status_code == 503 and "not available" in response.json()["detail"]


def test_a_vote_is_stored_scrubbed_and_a_later_vote_replaces_it(config, tmp_path):
    db = FakeDB()
    client = start(feedback_app(config, tmp_path, db))
    check = client.post("/verify", json={"text": PHONE_TEXT}, headers={"X-VeriFact-Client": "web"}).json()
    first = client.post("/feedback", json={"check_id": check["check_id"], "rating": "down"})
    assert first.status_code == 200 and first.json()["saved"] is True
    second = client.post("/feedback", json={"check_id": check["check_id"], "rating": "down", "reason": "outdated",
                                            "comment": COMMENT})
    assert second.status_code == 200
    votes = upserts(db)
    assert [(v["check_id"], v["set_rating"], v["set_reason"]) for v in votes] == [
        (check["check_id"], "down", None), (check["check_id"], "down", "outdated")]
    assert votes[1]["comment"] == "Wrong! Ask me on [PHONE] or [EMAIL], Aadhaar irrelevant."
    assert votes[1]["channel"] == "web" and votes[1]["request_id"].hex == check["request_id"]
    assert votes[1]["verdict"] == "FALSE" and votes[1]["model_key"]
    claims = claim_inserts(db)
    assert claims[0]["claim"].startswith("Call [PHONE] now:") and claims[0]["evidence_ids"] == ["p1"]
    everything = repr(db.committed)
    assert "9876543210" not in everything and "98765 43210" not in everything and "example.com" not in everything


def test_the_bot_key_votes_on_the_bot_channel(config, tmp_path):
    db, key = FakeDB(), "bot-key-for-the-test"
    client = start(feedback_app(config, tmp_path, db, env={"VERIFACT_API_KEY_HASHES": f"bot={hash_key(key)}"}))
    check = client.post("/verify", json={"text": PHONE_TEXT}, headers={"X-API-Key": key}).json()
    assert client.post("/feedback", json={"check_id": check["check_id"], "rating": "up"},
                       headers={"X-API-Key": key}).status_code == 200
    assert upserts(db)[0]["channel"] == "bot"
    assert client.post("/feedback", json={"check_id": check["check_id"], "rating": "up"},
                       headers={"X-API-Key": "wrong"}).status_code == 401


@pytest.mark.parametrize("body", [
    {"check_id": "x" * 22, "rating": "up", "claim": "client-supplied text"},     # extra="forbid"
    {"check_id": "x" * 22, "rating": "meh"},
    {"check_id": "x" * 22, "rating": "down", "reason": "because"},
    {"check_id": "short", "rating": "up"},
    {"check_id": "x" * 22, "rating": "up", "comment": "c" * (COMMENT_MAX_CHARS + 1)},
])
def test_feedback_refuses_anything_but_its_fields(config, tmp_path, body):
    db = FakeDB()
    client = start(feedback_app(config, tmp_path, db))
    response = client.post("/feedback", json=body)
    assert response.status_code == 422
    assert "client-supplied" not in response.text                   # the 422 body never echoes input
    assert upserts(db) == []


def test_an_unknown_or_expired_check_is_404(config, tmp_path):
    client = start(feedback_app(config, tmp_path, FakeDB()))
    response = client.post("/feedback", json={"check_id": new_check_id(), "rating": "up"})
    assert response.status_code == 404 and "24 hours" in response.json()["detail"]


def test_a_vote_the_database_cannot_take_is_503_and_says_nothing_was_stored(config, tmp_path):
    db = FakeDB()
    client = start(feedback_app(config, tmp_path, db))
    check = client.post("/verify", json={"text": PHONE_TEXT}).json()
    db.fail = True
    response = client.post("/feedback", json={"check_id": check["check_id"], "rating": "up"})
    assert response.status_code == 503 and "nothing was stored" in response.json()["detail"]
    assert response.headers["Retry-After"] == "60"


def test_feedback_has_its_own_rate_limit(config, tmp_path):
    limits = {"api": {"rate_limits": {"enabled": True, "anonymous": ["2/minute"], "api_key": ["9/minute"]}},
              "feedback": {"rate_limits": {"enabled": True, "anonymous": ["2/minute"], "api_key": ["9/minute"]}}}
    client = start(feedback_app(config, tmp_path, FakeDB(), **limits))
    check = client.post("/verify", json={"text": PHONE_TEXT}).json()
    statuses = [client.post("/feedback", json={"check_id": check["check_id"], "rating": "up"}).status_code
                for _ in range(3)]
    assert statuses == [200, 200, 429]
    assert client.post("/verify", json={"text": "Ranchi is in Jharkhand."}).status_code == 200   # its own counter


def test_feedback_logs_hold_no_text(config, tmp_path):
    stream = io.StringIO()
    client = start(feedback_app(config, tmp_path, FakeDB()))
    configure_logging("INFO", stream)
    check = client.post("/verify", json={"text": PHONE_TEXT}, headers={"X-VeriFact-Client": "web"}).json()
    client.post("/feedback", json={"check_id": check["check_id"], "rating": "down", "reason": "other",
                                   "comment": COMMENT})
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    vote = next(line for line in lines if line.get("path") == "/feedback")
    assert (vote["rating"], vote["reason"], vote["channel"]) == ("down", "other", "web")
    assert vote["scrubbed"] == {"phone": 2, "email": 1}
    text = stream.getvalue()
    for secret in ("Wrong!", "Zorblax", "9876543210", "example.com", check["check_id"]):
        assert secret not in text
    logging.getLogger("verifact").handlers.clear()


def test_the_check_log_row_and_the_vote_share_the_request_id(config, tmp_path):
    from tests.test_api import written_checks
    db = FakeDB()
    client = start(feedback_app(config, tmp_path, db))
    check = client.post("/verify", json={"text": PHONE_TEXT}).json()
    client.post("/feedback", json={"check_id": check["check_id"], "rating": "up"})
    assert wait_for(lambda: written_checks(db))
    assert written_checks(db)[0]["request_id"] == upserts(db)[0]["request_id"]
    assert written_checks(db)[0]["message_hmac"] == upserts(db)[0]["message_hmac"]
