"""The bot: a long-polling loop that reads messages, and one worker that runs the checks one at a time.

    poll loop ──(getUpdates, 50 s long poll)──> handle each message ──> reply at once
                                                     │ a text to check
                                                     ▼
                              queue (at most queue_size) ──> worker: one POST /verify at a time
                                                                     └─> edit "Checking…" into the result

Why one at a time: the API serves one inference at a time with a queue of 2 (configs, M3). If the bot
sent several checks at once it could fill that queue by itself and web users would get 503s. Through
one worker, bot users wait in the bot's own queue instead, and the API never sees more than one of them.

Feedback (M4): a result that can be rated gets 👍/👎 buttons. A press arrives as a callback_query and is
handled in the polling loop itself (POST /feedback is quick and needs no model, so it doesn't wait behind
the checks): 👍 is saved; 👎 is saved, then the buttons turn into reasons, and a reason replaces the vote.
Presses have their own per-user limit. Only private chats; no free-text comments in the bot.

Failure rules (docs/operations.md, "The bot and deploys"):
  * Telegram unreachable or answering errors: log it, back off (2, 4, ... 60 s), keep going. The
    heartbeat is touched on every loop iteration, so the container stays healthy and a Telegram outage
    never rolls back a deploy.
  * The token is rejected (401/404), or the worker crashed: our own fault, so the bot exits and
    Docker restarts it; deploy.sh rolls back a release whose bot keeps failing.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import format as fmt
from .api import ApiClient
from .limits import UserLimiter
from .logs import event
from .telegram import TelegramClient, TelegramError, TokenRejected

log = logging.getLogger("verifact.bot")

MEDIA_KINDS = ("photo", "video", "animation", "voice", "audio", "video_note", "document", "sticker",
               "location", "contact", "poll", "dice", "venue")


class WorkerCrashed(Exception):
    """The worker task ended unexpectedly: a bug in our code."""


@dataclass
class Job:
    chat_id: int
    reply_to: int
    status_id: int | None      # the "Checking…" message, edited into the result
    text: str
    user: str                  # salted hash, for logs only


class Heartbeat:
    def __init__(self, path: str):
        self.path = Path(path)

    def beat(self) -> None:
        try:
            self.path.touch()
        except OSError as error:
            event(log, "heartbeat_failed", logging.WARNING, error=type(error).__name__)


class Bot:
    def __init__(self, cfg: dict, telegram: TelegramClient, api: ApiClient, limiter: UserLimiter,
                 heartbeat: Heartbeat, cache_hours: int = 24, callback_limiter: UserLimiter | None = None):
        self.cfg, self.tg, self.api, self.limiter, self.heartbeat = cfg, telegram, api, limiter, heartbeat
        self.cache_hours = cache_hours
        limits = cfg.get("callback_limits") or {"per_minute": 10, "per_day": 200}
        self.callback_limiter = callback_limiter or UserLimiter(int(limits["per_minute"]), int(limits["per_day"]))
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=int(cfg["queue_size"]))
        self.current: Job | None = None
        self.offset: int | None = None
        self.down_since: float | None = None

    # ---- the polling loop ---------------------------------------------------------------------
    async def run(self, stop: asyncio.Event) -> None:
        worker = asyncio.create_task(self.work(), name="worker")
        try:
            await self.connect(stop)
            backoff = float(self.cfg["backoff_initial_s"])
            while not stop.is_set():
                self.heartbeat.beat()
                if worker.done():
                    raise WorkerCrashed()
                try:
                    updates = await self.poll(stop)
                except TokenRejected:
                    raise
                except (httpx.HTTPError, TelegramError) as error:
                    await self.telegram_failed(error, backoff, stop)
                    backoff = min(backoff * 2, float(self.cfg["backoff_max_s"]))
                    continue
                backoff = float(self.cfg["backoff_initial_s"])
                self.telegram_ok()
                for update in updates if isinstance(updates, list) else []:
                    if not isinstance(update, dict):
                        continue
                    self.offset = max(self.offset or 0, int(update.get("update_id", 0)) + 1)
                    try:
                        await self.handle(update)
                    except TokenRejected:
                        raise
                    except Exception as error:
                        # Skip this one update. Crashing instead would loop: the offset only reaches Telegram
                        # with the next getUpdates, so after a restart the same update would come back.
                        event(log, "update_failed", logging.ERROR, error=type(error).__name__)
                    self.heartbeat.beat()
        finally:
            await self.shutdown(worker)

    async def connect(self, stop: asyncio.Event) -> None:
        """getMe until it works: checks the token at start. Only a rejected token stops the bot."""
        backoff = float(self.cfg["backoff_initial_s"])
        while not stop.is_set():
            self.heartbeat.beat()
            try:
                me = await self.tg.get_me()
            except TokenRejected:
                raise
            except (httpx.HTTPError, TelegramError) as error:
                await self.telegram_failed(error, backoff, stop)
                backoff = min(backoff * 2, float(self.cfg["backoff_max_s"]))
                continue
            self.telegram_ok()
            event(log, "bot_started", username=(me or {}).get("username") if isinstance(me, dict) else None,
                  queue=self.queue.maxsize)
            return

    async def poll(self, stop: asyncio.Event) -> list[dict]:
        task = asyncio.ensure_future(self.tg.get_updates(self.offset, int(self.cfg["poll_timeout_s"])))
        stopper = asyncio.ensure_future(stop.wait())
        done, _ = await asyncio.wait({task, stopper}, return_when=asyncio.FIRST_COMPLETED)
        if task not in done:                      # stopping: don't wait up to 50 s for the long poll
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            return []
        stopper.cancel()
        return task.result()

    async def telegram_failed(self, error: Exception, backoff: float, stop: asyncio.Event) -> None:
        if self.down_since is None:
            self.down_since = time.monotonic()
        if isinstance(error, TelegramError) and error.status == 409:
            # Another getUpdates with this token (a second copy of the bot), or a webhook is set.
            event(log, "telegram_conflict", logging.WARNING, status=409, backoff_s=backoff)
        else:
            event(log, "telegram_unreachable", logging.WARNING, error=type(error).__name__,
                  status=getattr(error, "status", None), backoff_s=backoff)
        wait = max(backoff, float(getattr(error, "retry_after", None) or 0))
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=wait)

    def telegram_ok(self) -> None:
        if self.down_since is not None:
            event(log, "telegram_reachable_again", seconds=round(time.monotonic() - self.down_since, 1))
            self.down_since = None

    # ---- one incoming update ------------------------------------------------------------------
    async def handle(self, update: dict) -> None:
        if isinstance(update.get("callback_query"), dict):
            await self.handle_button(update["callback_query"])
            return
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat, sender = message.get("chat") or {}, message.get("from") or {}
        if chat.get("type") != "private":
            # Groups: the bot only works in private chats, so nobody's group messages reach the API.
            await self.send(lambda: self.tg.leave_chat(chat.get("id")), "left_group")
            event(log, "left_group", kind=chat.get("type"))
            return
        if sender.get("is_bot") or "id" not in sender:
            return
        user_id, chat_id, message_id = sender["id"], chat.get("id"), message.get("message_id")
        user = self.limiter.tag(user_id)
        text = message.get("text")

        if not isinstance(text, str):
            kind = next((k for k in MEDIA_KINDS if k in message), "other")
            reply = fmt.CAPTION_REFUSED if kind == "photo" and message.get("caption") else fmt.TEXT_ONLY
            event(log, "not_text", user=user, kind=kind)
            await self.reply(chat_id, message_id, reply)
            return
        if text.startswith("/"):
            command = text.split()[0].split("@")[0].lower()
            known = command in ("/start", "/help")
            event(log, "command", user=user, kind=command if known else "unknown")
            await self.reply(chat_id, message_id,
                             fmt.start_text(self.cfg, self.cache_hours) if known else fmt.UNKNOWN_COMMAND)
            return
        text = text.strip()
        if not text:
            return
        length = len(text)
        if length > int(self.cfg["max_chars"]):
            event(log, "too_long", user=user, limit=int(self.cfg["max_chars"]))
            await self.reply(chat_id, message_id, fmt.too_long(int(self.cfg["max_chars"]), length))
            return
        allowed, wait, window = self.limiter.check(user_id)
        if not allowed:
            event(log, "rate_limited", user=user, limit=window, retry_after=wait)
            await self.reply(chat_id, message_id, fmt.rate_limited(window, wait))
            return
        if self.queue.full():
            event(log, "busy_refused", user=user, queue=self.queue.qsize())
            await self.reply(chat_id, message_id, fmt.BUSY)
            return
        ahead = self.queue.qsize() + (1 if self.current else 0)
        status = await self.reply(chat_id, message_id, fmt.checking_text(ahead, int(self.cfg["seconds_per_check"])))
        self.queue.put_nowait(Job(chat_id, message_id, (status or {}).get("message_id"), text, user))
        event(log, "queued", user=user, queue=ahead)

    # ---- a 👍/👎 or reason button ----------------------------------------------------------------
    async def handle_button(self, query: dict) -> None:
        answer = None
        try:
            message, sender = query.get("message") or {}, query.get("from") or {}
            chat = message.get("chat") or {}
            if chat.get("type") != "private" or sender.get("is_bot") or "id" not in sender:
                return
            parsed = fmt.parse_callback(query.get("data"))
            if parsed is None:
                return
            rating, check_id, reason = parsed
            user = self.limiter.tag(sender["id"])
            allowed, wait, window = self.callback_limiter.check(sender["id"])
            if not allowed:
                event(log, "feedback_limited", user=user, limit=window, retry_after=wait)
                answer = fmt.FEEDBACK_LIMITED
                return
            result = await self.api.feedback(check_id, rating, reason)
            event(log, "feedback", user=user, rating=rating, reason=reason, kind=result.kind, status=result.status,
                  api_ms=result.api_ms)
            chat_id, message_id = chat.get("id"), message.get("message_id")
            if result.kind == "ok":
                asking = rating == "down" and reason is None
                answer = fmt.FEEDBACK_ASK_REASON if asking else fmt.FEEDBACK_SAVED
                markup = fmt.reason_keyboard(check_id) if asking else fmt.NO_KEYBOARD
            else:
                answer = fmt.feedback_answer(result.kind)
                markup = fmt.NO_KEYBOARD if result.kind == "expired" else None     # otherwise: try again later
            if markup is not None and message_id is not None:
                await self.send(lambda: self.tg.edit_reply_markup(chat_id, message_id, markup), "edit_keyboard")
        finally:
            if query.get("id") is not None:
                await self.send(lambda: self.tg.answer_callback(query["id"], answer), "answer_button")

    # ---- the worker: one API call at a time ---------------------------------------------------
    async def work(self) -> None:
        while True:
            job = await self.queue.get()
            self.current = job
            try:
                await self.check(job)
            except asyncio.CancelledError:
                raise
            except Exception as error:     # one bad job must never stop the worker
                event(log, "check_crashed", logging.ERROR, user=job.user, error=type(error).__name__)
                with contextlib.suppress(Exception):
                    await self.deliver(job, fmt.api_problem("error", None))
            finally:
                self.current = None
                self.queue.task_done()

    async def check(self, job: Job) -> None:
        await self.send(lambda: self.tg.send_typing(job.chat_id), "typing")
        result = await self.api.verify(job.text)
        keyboard = None
        if result.kind == "ok":
            body = result.body
            text = fmt.result_text(body, int(self.cfg["max_claims_shown"]), int(self.cfg["snippet_chars"]))
            if fmt.parse_callback(f"fb:u:{body.get('check_id')}"):        # the server takes feedback
                keyboard = fmt.feedback_keyboard(body["check_id"])
            event(log, "check_done", user=job.user, verdict=body.get("verdict"), language=body.get("language"),
                  claims=len(body.get("claims") or []), cached=body.get("cached"), api_ms=result.api_ms)
        else:
            text = fmt.api_problem(result.kind, result.retry_after)
            event(log, "check_failed", logging.WARNING, user=job.user, kind=result.kind, status=result.status,
                  retry_after=result.retry_after, api_ms=result.api_ms)
        await self.deliver(job, text, keyboard)

    async def deliver(self, job: Job, text: str, keyboard: dict | None = None) -> None:
        """Edit the "Checking…" message into the answer; if that fails, send the answer as a new message."""
        if job.status_id is not None:
            try:
                await self.tg.edit_message(job.chat_id, job.status_id, text, reply_markup=keyboard)
                return
            except (httpx.HTTPError, TelegramError) as error:
                event(log, "edit_failed", logging.WARNING, user=job.user, error=type(error).__name__,
                      status=getattr(error, "status", None))
        await self.reply(job.chat_id, job.reply_to, text, keyboard)

    # ---- sending ------------------------------------------------------------------------------
    async def reply(self, chat_id: int, message_id: int | None, text: str, keyboard: dict | None = None) -> dict | None:
        return await self.send(lambda: self.tg.send_message(chat_id, text, reply_to=message_id, reply_markup=keyboard),
                               "send")

    async def send(self, call, kind: str):
        """A Telegram call whose failure is logged (type only) and otherwise ignored."""
        try:
            return await call()
        except TokenRejected:
            raise
        except (httpx.HTTPError, TelegramError) as error:
            event(log, "telegram_send_failed", logging.WARNING, kind=kind, error=type(error).__name__,
                  status=getattr(error, "status", None))
            return None

    async def shutdown(self, worker: asyncio.Task) -> None:
        """Stop the worker and tell everyone still waiting to send their message again."""
        current = self.current             # read before cancelling: the worker clears it on the way out
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await worker
        waiting = ([current] if current else []) + [self.queue.get_nowait() for _ in range(self.queue.qsize())]
        if waiting:
            event(log, "stopped_with_waiting_checks", queue=len(waiting))
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.gather(*(self.deliver(job, fmt.RESTARTING) for job in waiting),
                                                      return_exceptions=True), timeout=5)
