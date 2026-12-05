"""Locust load test for POST /verify.

Usually run through scripts/run_loadtest.py, which sets:
    LOADTEST_MODE      uncached (cache off, or every message new to the cache) | cached (pre-warmed)
    LOADTEST_API_KEY   a key whose hash the server was given
    LOADTEST_MESSAGES  JSON file with the messages (default loadtest/messages.json)
    LOADTEST_ONCE      "1": send each message once, in order, then stop. Used against a running
                       server (--url), whose cache is on: a message sent twice would be a cache hit.
    LOADTEST_RATE      requests per second per user (default: none, i.e. no wait between requests)
    LOADTEST_SERVER_TIMES  file to write the server's own latency_ms of every 200 response (JSON list)

Messages are single-claim messages written for VeriFact (the relevance claims), never
collected fact-check text. Without LOADTEST_RATE each user sends its next request as soon as
the last one returns, so N users = N requests always in flight.
"""

from __future__ import annotations

import json
import os
import random
import threading
from pathlib import Path

import gevent
from locust import HttpUser, constant, constant_throughput, events, task

MODE = os.environ.get("LOADTEST_MODE", "uncached")
MESSAGES = json.loads(Path(os.environ.get("LOADTEST_MESSAGES", Path(__file__).with_name("messages.json")))
                      .read_text(encoding="utf-8"))
HEADERS = {"X-API-Key": os.environ["LOADTEST_API_KEY"]} if os.environ.get("LOADTEST_API_KEY") else {}
ONCE = os.environ.get("LOADTEST_ONCE") == "1"
RATE = float(os.environ["LOADTEST_RATE"]) if os.environ.get("LOADTEST_RATE") else None
SERVER_TIMES_FILE = os.environ.get("LOADTEST_SERVER_TIMES")

_queue = list(MESSAGES)
_lock = threading.Lock()
_in_flight = 0
server_times: list[float] = []


def next_message() -> str | None:
    """Once mode: the next unsent message, or None when all are sent. Otherwise a random one."""
    if not ONCE:
        return random.choice(MESSAGES)
    with _lock:
        return _queue.pop(0) if _queue else None


@events.test_stop.add_listener
def _write_server_times(**_kwargs) -> None:
    if SERVER_TIMES_FILE:
        Path(SERVER_TIMES_FILE).write_text(json.dumps(server_times), encoding="utf-8")


class VerifyUser(HttpUser):
    wait_time = constant_throughput(RATE) if RATE else constant(0)

    @task
    def verify(self) -> None:
        global _in_flight
        text = next_message()
        if text is None:
            # All sent: stop once the other users' requests have returned (a request cut off here
            # would still run on the server and fill its cache without being measured).
            if _in_flight == 0:
                self.environment.runner.quit()
            else:
                gevent.sleep(0.5)
            return
        with _lock:
            _in_flight += 1
        try:
            self._post(text)
        finally:
            with _lock:
                _in_flight -= 1

    def _post(self, text: str) -> None:
        with self.client.post("/verify", json={"text": text}, headers=HEADERS, name="/verify",
                              catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            body = response.json()
            server_times.append(body.get("latency_ms"))
            if MODE == "cached" and not body["cached"]:
                response.failure("expected a cache hit")
            elif MODE == "uncached" and body["cached"]:
                response.failure("expected a cache miss")
            else:
                response.success()
