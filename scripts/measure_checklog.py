"""Measure what the check log (M4) costs the API: time added to a request, writer CPU per record, memory.

    python scripts/measure_checklog.py --out results/serving/checklog_overhead.json            # no database
    python scripts/measure_checklog.py --host postgres --password-file /run/verifact-secrets/db_password \
        --out results/serving/checklog_overhead.json                                           # + real Postgres

Per request, the API adds only this on the event loop: the HMAC of the message it has already cleaned,
the record, and a queue put. That is what "enqueue" times. The writer thread's work (one transaction per
record) is timed separately, as process CPU seconds per record while the main thread sleeps. Memory: the process's resident set before
psycopg is imported, after, and with the writer's connection open (Linux /proc only).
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

from verifact.labels import REFUTES
from verifact.preprocess.clean import clean_text
from verifact.store.checklog import CheckRecord, ClaimRow, cleaned_hmac
from verifact.store.writer import CheckLogWriter

MESSAGE = ("Forwarded as received: the state government has announced that from next month every family will "
           "get free electricity up to 300 units, and the scheme was approved in yesterday's cabinet meeting.")
KEY = b"k" * 43
CLEANED = clean_text(MESSAGE)            # the API cleans every message anyway, before the check log


def rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None
    return None


def make_record() -> CheckRecord:
    return CheckRecord(created_at=datetime.now(timezone.utc), request_id=uuid.uuid4().hex, channel="web",
                       status=200, message_hmac=cleaned_hmac(KEY, CLEANED), hmac_key_id=1, language="en",
                       verdict="FALSE", n_claims=2, cache_hit=False, latency_ms=8000, model_key="0" * 16,
                       verifier_sha256="d04da90d", git_sha="0" * 40,
                       claims=(ClaimRow(0, REFUTES, 0.97, "p1", ("p1", "p2", "p3")),
                               ClaimRow(1, REFUTES, 0.88, "p7", ("p7", "p8"))))


class NullConnection:
    """No database: what the API pays with the writer's thread doing nothing."""

    def execute(self, *args):
        pass

    def close(self):
        pass


def time_enqueue(writer: CheckLogWriter, n: int) -> dict:
    samples = []
    for _ in range(n):
        began = time.perf_counter_ns()
        writer.submit(make_record())
        samples.append((time.perf_counter_ns() - began) / 1000)
        if len(samples) % 200 == 0:
            drain(writer)                    # requests come seconds apart: the queue is normally empty
    samples.sort()
    return {"n": n, "median_us": round(statistics.median(samples), 1),
            "p99_us": round(samples[int(n * 0.99)], 1), "max_us": round(samples[-1], 1),
            "dropped": writer.dropped_total}


def drain(writer: CheckLogWriter, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while writer._queue.qsize() and time.monotonic() < end:
        time.sleep(0.01)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", help="Postgres host (omit: no database, enqueue only)")
    parser.add_argument("--password-file", type=Path)
    parser.add_argument("--records", type=int, default=2000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": platform.python_version(),
              "machine": platform.machine(), "rss_mb": {"start": rss_mb()}}
    if args.host:
        import psycopg  # noqa: F401 - timed: what the API's import adds
        report["rss_mb"]["after_import_psycopg"] = rss_mb()
        from verifact.store.writer import postgres_connector
        cfg = {"host": args.host, "port": 5432, "dbname": "verifact", "user": "verifact_app", "connect_timeout_s": 3}
        connect = postgres_connector(cfg, args.password_file)
    else:
        connect = NullConnection

    writer = CheckLogWriter(connect, queue_size=1000)
    writer.start()
    deadline = time.monotonic() + 10
    while writer.state != "ok" and time.monotonic() < deadline:
        time.sleep(0.05)
    report["rss_mb"]["writer_connected"] = rss_mb()
    report["enqueue"] = time_enqueue(writer, 5000)

    if args.host:
        drain(writer)
        time.sleep(0.2)                                 # the last queued record is being written
        before, dropped_before = writer.written, writer.dropped_total
        cpu, wall = time.process_time(), time.perf_counter()
        for _ in range(args.records):
            while not writer.submit(make_record()):     # never drop here: measuring the writer, not the queue
                writer.dropped["queue_full"] -= 1
                time.sleep(0.001)
        while writer.written - before < args.records and writer.state == "ok":
            time.sleep(0.01)
        cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
        report["writer"] = {"records": writer.written - before, "seconds": round(wall, 2),
                            "records_per_s": round((writer.written - before) / wall),
                            "cpu_ms_per_record": round(cpu * 1000 / args.records, 3),
                            "dropped": writer.dropped_total - dropped_before}
        report["rss_mb"]["after_writes"] = rss_mb()
    writer.stop()
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
