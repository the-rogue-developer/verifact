"""python -m verifact.bot: start the Telegram bot.

Exit codes (Docker restarts the bot after any of them; deploy.sh rolls a release back when it keeps failing):
  0  stopped by SIGTERM/SIGINT (docker stop, a deploy)
  2  a fault in our configuration: bad configs/bot.yaml, a missing/unreadable/malformed secret file,
     or Telegram rejected the token (wrong or revoked)
  1  a bug: the worker crashed, or an uncaught exception (logged as its type only)
Telegram being unreachable is NOT a reason to exit: the bot logs it and keeps retrying.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys

import httpx

from . import logs
from .api import ApiClient
from .app import Bot, Heartbeat, WorkerCrashed
from .config import TOKEN_SHAPE, ConfigError, SecretError, load_bot_config, read_secret
from .limits import UserLimiter
from .telegram import TelegramClient, TokenRejected

log = logging.getLogger("verifact.bot")


async def serve(cfg: dict, token: str, api_key: str) -> int:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):     # Windows (local runs only)
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
    # One connection pool for both; each call passes its own timeout.
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=10), follow_redirects=False) as http:
        bot = Bot(cfg, TelegramClient(token, http, cfg["telegram_url"]),
                  ApiClient(cfg["api_url"], api_key, http, float(cfg["api_timeout_s"]), float(cfg["feedback_timeout_s"])),
                  UserLimiter(int(cfg["user_limits"]["per_minute"]), int(cfg["user_limits"]["per_day"])),
                  Heartbeat(cfg["heartbeat_path"]), cache_hours=int(cfg["cache_hours"]))
        try:
            await bot.run(stop)
        except TokenRejected as error:
            logs.event(log, "token_rejected", logging.CRITICAL, status=error.status, exit_code=2)
            return 2
        except WorkerCrashed:
            logs.event(log, "worker_crashed", logging.CRITICAL, exit_code=1)
            return 1
    logs.event(log, "bot_stopped", exit_code=0)
    return 0


def main() -> int:
    logs.setup(os.environ.get("VERIFACT_BOT_LOG_LEVEL", "INFO"))
    try:
        cfg = load_bot_config()
        logs.setup(cfg.get("log_level", "INFO"))
    except ConfigError as error:
        logs.event(log, "config_invalid", logging.CRITICAL, error=str(error), exit_code=2)
        return 2
    try:
        token = read_secret(cfg["token_file"], "telegram_bot_token", TOKEN_SHAPE)
        api_key = read_secret(cfg["api_key_file"], "bot_api_key")
    except SecretError as error:
        logs.event(log, "secret_invalid", logging.CRITICAL, secret=error.name, error=error.reason, exit_code=2)
        return 2
    return asyncio.run(serve(cfg, token, api_key))


if __name__ == "__main__":
    sys.exit(main())
