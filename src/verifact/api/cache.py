"""Verdict cache: Redis when REDIS_URL is set, otherwise an in-process LRU.

Key = sha256(cleaned message, model key). "Cleaned" is exactly ``clean_text``,
the first step of the pipeline: two messages with the same cleaned text get
the same claims, evidence and verdict, so they may share an entry. (No extra
normalisation such as lower-casing: the claim extractor looks at capital
letters, so that could hand back a verdict the pipeline would not give.)

The model key holds the verifier fingerprint, the backends and the config hash,
so a model or threshold change never serves an old verdict.

A cache failure is never a request failure: Redis errors count as a miss.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict

from ..preprocess.clean import clean_text

PREFIX = "verifact:verdict:v1:"


def model_key(info: dict) -> str:
    parts = [info.get(name) for name in ("verifier_sha256", "verifier_backend", "reranker_backend", "config_sha256")]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def cache_key(text: str, model: str, include_retrieved: bool) -> str:
    payload = json.dumps([clean_text(text), model, include_retrieved], ensure_ascii=False)
    return PREFIX + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MemoryCache:
    kind = "memory"

    def __init__(self, max_entries: int = 1024, ttl_s: float = 86400, clock=time.monotonic):
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_entries, self.ttl_s, self._clock = max_entries, ttl_s, clock

    def get(self, key: str) -> dict | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires, value = item
            if expires <= self._clock():
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return json.loads(value)

    def set(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = (self._clock() + self.ttl_s, json.dumps(value, ensure_ascii=False))
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def ping(self) -> bool:
        return True


class RedisCache:
    kind = "redis"

    def __init__(self, url: str, ttl_s: float = 86400, timeout_s: float = 0.5, client=None):
        if client is None:
            import redis

            client = redis.Redis.from_url(url, socket_timeout=timeout_s, socket_connect_timeout=timeout_s)
        self.client, self.ttl_s = client, int(ttl_s)
        self.errors = 0

    def get(self, key: str) -> dict | None:
        try:
            value = self.client.get(key)
        except Exception:  # noqa: BLE001 - a cache outage is a miss
            self.errors += 1
            return None
        return json.loads(value) if value is not None else None

    def set(self, key: str, value: dict) -> None:
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False), ex=self.ttl_s)
        except Exception:  # noqa: BLE001
            self.errors += 1

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:  # noqa: BLE001
            return False


class NoCache:
    kind = "disabled"

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, value: dict) -> None:
        pass

    def ping(self) -> bool:
        return True


def make_cache(cfg: dict, redis_url: str | None):
    if not cfg.get("enabled", True):
        return NoCache()
    if redis_url:
        return RedisCache(redis_url, cfg["ttl_s"], cfg.get("redis_timeout_s", 0.5))
    return MemoryCache(cfg.get("memory_entries", 1024), cfg["ttl_s"])
