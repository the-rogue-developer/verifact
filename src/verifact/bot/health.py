"""The bot container's healthcheck: python -m verifact.bot.health (exit 0 = healthy).

Healthy while the heartbeat file is younger than heartbeat_stale_s. The polling loop touches it on every
iteration, including after a failed poll and its backoff, so this says "the loop is alive and handling
errors", not "Telegram is reachable" (see app.py and docs/operations.md).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from .config import ConfigError, load_bot_config


def heartbeat_age(path: str, now: float | None = None) -> float | None:
    try:
        mtime = Path(path).stat().st_mtime
    except OSError:
        return None
    return (time.time() if now is None else now) - mtime


def main() -> int:
    try:
        cfg = load_bot_config()
    except ConfigError:
        return 1
    age = heartbeat_age(cfg["heartbeat_path"])
    return 0 if age is not None and age < float(cfg["heartbeat_stale_s"]) else 1


if __name__ == "__main__":
    sys.exit(main())
