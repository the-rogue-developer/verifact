"""The bot's settings (configs/bot.yaml) and its two secrets, read from files.

A problem here is a fault in OUR release or its configuration, so the bot exits at start (code 2):
Docker restarts it, and deploy.sh rolls the release back when it keeps failing. See docs/operations.md.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..config import load_config
from .telegram import POLL_GRACE_S

DEFAULT_CONFIG = "configs/bot.yaml"
TOKEN_SHAPE = re.compile(r"^\d{5,16}:[A-Za-z0-9_-]{30,}$")      # BotFather tokens: <bot id>:<35 characters>

POSITIVE = ("api_timeout_s", "poll_timeout_s", "backoff_initial_s", "backoff_max_s", "queue_size",
            "seconds_per_check", "cache_hours", "max_chars", "max_claims_shown", "snippet_chars", "heartbeat_stale_s",
            "feedback_timeout_s", "feedback_hours")


class ConfigError(Exception):
    """The configuration is invalid. The message names the setting, never a secret value."""


class SecretError(Exception):
    def __init__(self, name: str, reason: str):
        super().__init__(f"{name}: {reason}")
        self.name, self.reason = name, reason       # reason: missing | unreadable | empty | malformed


def load_bot_config(path: str | None = None, env: dict | None = None) -> dict:
    env = os.environ if env is None else env
    overrides = [item for item in env.get("VERIFACT_BOT_SET", "").split(";") if item.strip()]
    try:
        cfg = load_config(path or env.get("VERIFACT_BOT_CONFIG", DEFAULT_CONFIG), overrides)["bot"]
    except (OSError, KeyError, ValueError) as error:
        raise ConfigError(f"cannot load the bot config ({type(error).__name__})") from None
    for key in POSITIVE:
        if not isinstance(cfg.get(key), (int, float)) or cfg[key] <= 0:
            raise ConfigError(f"bot.{key} must be a positive number")
    for section in ("user_limits", "callback_limits"):
        limits = cfg.get(section) or {}
        for key in ("per_minute", "per_day"):
            if not isinstance(limits.get(key), int) or limits[key] <= 0:
                raise ConfigError(f"bot.{section}.{key} must be a positive integer")
    # The longest gap between two heartbeats: a long poll that ends in a timeout, then the longest backoff.
    if cfg["heartbeat_stale_s"] <= cfg["poll_timeout_s"] + POLL_GRACE_S + cfg["backoff_max_s"]:
        raise ConfigError("bot.heartbeat_stale_s must exceed poll_timeout_s + 15 + backoff_max_s")
    for key in ("api_url", "telegram_url", "heartbeat_path", "token_file", "api_key_file"):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ConfigError(f"bot.{key} must be set")
    return cfg


def read_secret(path: str, name: str, shape: re.Pattern | None = None) -> str:
    """The secret's value, stripped. Errors name the secret and the problem, never the value."""
    file = Path(path)
    if not file.exists():
        raise SecretError(name, "missing")
    try:
        value = file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        raise SecretError(name, "unreadable") from None
    if not value:
        raise SecretError(name, "empty")
    if shape is not None and not shape.match(value):
        raise SecretError(name, "malformed")
    return value
