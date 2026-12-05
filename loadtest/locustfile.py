"""Locust load test for POST /verify.

Usually run through scripts/run_loadtest.py, which starts the server and sets:
    LOADTEST_MODE      uncached (server started with cache.enabled=false) | cached (pre-warmed)
    LOADTEST_API_KEY   a throwaway key whose hash the server was given (generated per run)
    LOADTEST_MESSAGES  JSON file with the messages (default loadtest/messages.json)

Messages are single-claim messages written for VeriFact (the relevance claims), never
collected fact-check text. Each user sends its next request as soon as the last one
returns (no think time), so N users = N requests always in flight.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from locust import HttpUser, constant, task

MODE = os.environ.get("LOADTEST_MODE", "uncached")
MESSAGES = json.loads(Path(os.environ.get("LOADTEST_MESSAGES", Path(__file__).with_name("messages.json")))
                      .read_text(encoding="utf-8"))
HEADERS = {"X-API-Key": os.environ["LOADTEST_API_KEY"]} if os.environ.get("LOADTEST_API_KEY") else {}


class VerifyUser(HttpUser):
    wait_time = constant(0)

    @task
    def verify(self) -> None:
        text = random.choice(MESSAGES)
        with self.client.post("/verify", json={"text": text}, headers=HEADERS, name="/verify",
                              catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            elif MODE == "cached" and not response.json()["cached"]:
                response.failure("expected a cache hit")
            elif MODE == "uncached" and response.json()["cached"]:
                response.failure("expected a cache miss")
            else:
                response.success()
