"""Client identity, rate limits and the request-size limit.

Identity:
  * No X-API-Key header: an anonymous client, limited per IP address.
  * X-API-Key: a trusted client (e.g. the M5 Telegram bot) with its own, higher
    limit. The server stores only SHA-256 hashes of the keys (environment variable
    VERIFACT_API_KEY_HASHES, comma-separated), so neither git nor the server's
    environment holds a usable key. A wrong key is rejected (401), not silently
    treated as anonymous, so a misconfigured bot fails loudly.
    A hash may carry a name, ``name=hash`` (M4): the key named ``bot`` is the Telegram bot,
    which the check log records as its channel. Plain hashes still work (no name).

Limits use the ``limits`` library (the engine behind slowapi) with fixed windows.
Counters live in Redis when REDIS_URL is set, so they hold across workers and
restarts; otherwise in memory. If the limit store is down, requests are allowed
(fail open): an outage of Redis must not take the whole API down.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from dataclasses import dataclass

ANONYMOUS, API_KEY = "anonymous", "api_key"


@dataclass
class Client:
    tier: str                  # anonymous | api_key
    identity: str              # ip:<address> or key:<first 12 hex of the key hash>
    name: str | None = None    # the key's name from VERIFACT_API_KEY_HASHES (name=hash), if it has one


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")


def parse_key_hashes(value: str | None) -> list[tuple[str | None, str]]:
    """'hash,bot=hash' -> [(None, hash), ("bot", hash)]. Raises ValueError on anything but SHA-256 hex digests."""
    keys = []
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, digest = item.rpartition("=")
        name, digest = name.strip().lower() or None, digest.strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("VERIFACT_API_KEY_HASHES must hold comma-separated SHA-256 hex digests (optionally "
                             "name=digest), not raw keys")
        if name is not None and not _NAME.fullmatch(name):
            raise ValueError(f"API key names must be short lower-case words (a-z, 0-9, _ or -), not {name!r}")
        keys.append((name, digest))
    return keys


class InvalidApiKey(Exception):
    pass


def identify(api_key: str | None, client_ip: str | None, key_hashes: list[tuple[str | None, str]]) -> Client:
    if api_key is None:
        return Client(ANONYMOUS, f"ip:{client_ip or 'unknown'}")
    digest = hash_key(api_key)
    # compare_digest on every stored hash: the time taken does not reveal how much of a hash matched.
    matched = [(name, h) for name, h in key_hashes if hmac.compare_digest(digest, h)]
    if not matched:
        raise InvalidApiKey()
    name, h = matched[0]
    return Client(API_KEY, f"key:{h[:12]}", name)


def channel_of(client: Client, client_header: str | None) -> str:
    """The check log's channel: bot (the key named bot), web (anonymous, sent by the web page), or api.

    X-VeriFact-Client is a label the page sets, not a security boundary: anyone can send it, and it gives
    nothing but a different label in the statistics."""
    if client.tier == API_KEY:
        return "bot" if client.name == "bot" else "api"
    return "web" if (client_header or "").strip().lower() == "web" else "api"


class RateLimiter:
    """``scope`` keeps separate counters per endpoint group: /verify ("verify") and /feedback ("feedback")
    may both say "10/minute", and a vote must not use up a check (or the other way round)."""

    def __init__(self, cfg: dict, storage_uri: str = "memory://", scope: str = "verify"):
        from limits import parse_many, storage, strategies

        self.scope = scope
        self.enabled = cfg.get("enabled", True)
        self.rules = {ANONYMOUS: parse_many(";".join(cfg["anonymous"])),
                      API_KEY: parse_many(";".join(cfg["api_key"]))}
        self.storage = storage.storage_from_string(storage_uri)
        self.limiter = strategies.FixedWindowRateLimiter(self.storage)
        self.store_errors = 0

    def check(self, client: Client) -> tuple[bool, int, str | None]:
        """(allowed, retry_after_seconds, the limit that was hit)."""
        if not self.enabled:
            return True, 0, None
        try:
            for rule in self.rules[client.tier]:
                if not self.limiter.hit(rule, self.scope, client.tier, client.identity):
                    reset, _ = self.limiter.get_window_stats(rule, self.scope, client.tier, client.identity)
                    return False, max(1, int(reset - time.time()) + 1), str(rule)
        except Exception:  # noqa: BLE001 - fail open when the limit store is down
            self.store_errors += 1
        return True, 0, None


class BodySizeLimit:
    """Pure ASGI middleware: reject bodies over ``max_bytes`` with 413.

    It checks Content-Length first, and also counts the bytes as they stream
    in, so a chunked request without Content-Length can't get around it."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            return await _too_large(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await _too_large(send)


class _BodyTooLarge(Exception):
    pass


async def _too_large(send) -> None:
    body = b'{"detail":"request body too large"}'
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
