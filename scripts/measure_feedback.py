"""Measure what feedback (M4, PR B) costs: the time /verify adds to keep a check rateable, the time to
scrub a message, and the time to store a vote.

    python scripts/measure_feedback.py --out results/serving/feedback_overhead.json                 # memory only
    python scripts/measure_feedback.py --redis-url redis://redis:6379/0 --host postgres \\
        --password-file /run/verifact-secrets/db_password --out results/serving/feedback_overhead.json

* pending: what every /verify answer now does once the result is known: a new check_id, the pending entry
  (claims, labels, passage ids) and its write to Redis (or the in-memory store without --redis-url).
* scrub: verifact.privacy.scrub on one claim-sized text and on a 2,000-character message (the longest
  /verify accepts), Hindi and English, with and without details to remove.
* vote: build_record (scrubbing included) and FeedbackStore.save, one transaction, against Postgres.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from verifact.api.cache import MemoryCache, RedisCache
from verifact.labels import REFUTES
from verifact.privacy.scrub import scrub
from verifact.store.feedback import FeedbackStore, PendingChecks, build_record, new_check_id, pending_entry

CLAIM = "Call 9876543210 or mail ramesh@example.com: the state will give free electricity up to 300 units."
HINDI = "राज्य सरकार ने घोषणा की है कि अगले महीने से हर परिवार को 300 यूनिट तक मुफ्त बिजली मिलेगी। "
RESULT = {"verdict": "FALSE", "language": "en",
          "claims": [{"claim": CLAIM, "label": REFUTES, "confidence": 0.97,
                      "evidence": [{"passage_id": f"p{i}"} for i in range(3)]} for _ in range(3)]}


def timed(function, n: int) -> dict:
    samples = []
    for _ in range(n):
        began = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - began) / 1000)
    samples.sort()
    return {"n": n, "median_us": round(statistics.median(samples), 1), "p99_us": round(samples[int(n * 0.99)], 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--redis-url")
    parser.add_argument("--host", help="Postgres host (omit: no vote timing)")
    parser.add_argument("--password-file", type=Path)
    parser.add_argument("--votes", type=int, default=300)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": platform.python_version(),
              "machine": platform.machine()}

    cache = RedisCache(args.redis_url, ttl_s=86400) if args.redis_url else MemoryCache(5000, 86400)
    pending = PendingChecks(cache)
    entry_size = len(json.dumps(pending_entry(request_id=uuid.uuid4().hex, channel="web", result=RESULT,
                                              model_key="0" * 16, message_hmac=b"k" * 32, hmac_key_id=1)))

    def keep_rateable():
        pending.put(new_check_id(), pending_entry(request_id=uuid.uuid4().hex, channel="web", result=RESULT,
                                                  model_key="0" * 16, message_hmac=b"k" * 32, hmac_key_id=1))

    report["pending"] = {"store": cache.kind, "entry_bytes": entry_size, **timed(keep_rateable, 2000)}
    long_en = (CLAIM + " ") * (2000 // (len(CLAIM) + 1))
    long_hi = HINDI * (2000 // len(HINDI))
    report["scrub"] = {"claim_with_details": timed(lambda: scrub(CLAIM), 2000),
                       "message_2000_chars_en": timed(lambda: scrub(long_en), 500),
                       "message_2000_chars_hi": timed(lambda: scrub(long_hi), 500)}

    if args.host:
        from verifact.store.writer import postgres_connector
        cfg = {"host": args.host, "port": 5432, "dbname": "verifact", "user": "verifact_app", "connect_timeout_s": 3}
        store = FeedbackStore(postgres_connector(cfg, args.password_file))
        item = pending_entry(request_id=uuid.uuid4().hex, channel="web", result=RESULT, model_key="0" * 16,
                             message_hmac=b"k" * 32, hmac_key_id=1)
        assert store.save(build_record(new_check_id(), item, "up", None, None)[0])     # connect first

        def vote():
            record, _ = build_record(new_check_id(), item, "down", "outdated", "Old news, call 9876543210")
            assert store.save(record)

        report["vote"] = {"claims_per_vote": len(RESULT["claims"]), **timed(vote, args.votes)}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
