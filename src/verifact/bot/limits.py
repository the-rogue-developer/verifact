"""Per-Telegram-user rate limit and the salted user hash.

All bot users share one API key, so the API can't tell them apart: the bot limits each user itself.
Users are identified by HMAC-SHA256(salt, user id), with a random salt made at every start. The same
user gets the same hash within one run (enough for limits and for following one user's requests in
the logs), but the hash can't be turned back into the ID, nor matched across restarts or other systems.
Counters live in memory, so a restart resets them; that only ever makes the limit more lenient.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time


class UserLimiter:
    MAX_TRACKED = 10000          # beyond this, finished day windows are dropped

    def __init__(self, per_minute: int, per_day: int, clock=time.time, salt: bytes | None = None):
        self.per_minute, self.per_day, self.clock = per_minute, per_day, clock
        self._salt = salt if salt is not None else os.urandom(16)
        self._counts: dict[str, list[int]] = {}       # key -> [minute window, count, day window, count]

    def key(self, user_id: int) -> str:
        return hmac.new(self._salt, str(user_id).encode(), hashlib.sha256).hexdigest()

    def tag(self, user_id: int) -> str:
        """The 8-hex form used in logs."""
        return self.key(user_id)[:8]

    def check(self, user_id: int) -> tuple[bool, int, str | None]:
        """Count one message. (allowed, seconds until allowed again, "minute" | "day" | None)."""
        now = self.clock()
        minute, day = int(now // 60), int(now // 86400)
        key = self.key(user_id)
        if len(self._counts) > self.MAX_TRACKED:
            self._counts = {k: v for k, v in self._counts.items() if v[2] == day}
        entry = self._counts.setdefault(key, [minute, 0, day, 0])
        if entry[0] != minute:
            entry[0], entry[1] = minute, 0
        if entry[2] != day:
            entry[2], entry[3] = day, 0
        if entry[3] >= self.per_day:
            return False, int((day + 1) * 86400 - now) + 1, "day"
        if entry[1] >= self.per_minute:
            return False, int((minute + 1) * 60 - now) + 1, "minute"
        entry[1] += 1
        entry[3] += 1
        return True, 0, None
