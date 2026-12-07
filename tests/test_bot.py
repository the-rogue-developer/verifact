"""The Telegram bot (src/verifact/bot), offline: httpx.MockTransport stands in for Telegram and the API."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import time
from pathlib import Path

import httpx
import pytest
import yaml

from verifact.bot import format as fmt
from verifact.bot import logs as bot_logs
from verifact.bot.__main__ import main as bot_main
from verifact.bot.api import ApiClient
from verifact.bot.app import Bot, Heartbeat, WorkerCrashed
from verifact.bot.config import TOKEN_SHAPE, ConfigError, SecretError, load_bot_config, read_secret
from verifact.bot.health import heartbeat_age
from verifact.bot.health import main as health_main
from verifact.bot.limits import UserLimiter
from verifact.bot.telegram import TelegramClient, TelegramError, TokenRejected
from verifact.labels import NLI_LABELS

ROOT = Path(__file__).resolve().parents[1]
# Fake values, shaped like the real ones so the shape checks pass. Six digits: not a real bot id.
TOKEN = "123456:TEST-token-for-offline-tests-only-xx"
KEY = "test-bot-key-not-a-real-key-0123456789"
USER_ID, CHAT_ID = 987654321, 987654321
SECRET_TEXT = "Ranchi is the capital of Jharkhand."

API_BODY = {
    "request_id": "r1", "verdict": "TRUE", "confidence": 0.93, "language": "en", "note": "", "cached": False,
    "latency_ms": 8000.0, "model": {},
    "claims": [{
        "claim": SECRET_TEXT, "label": "SUPPORTS", "confidence": 0.93, "best_evidence_id": "p2",
        "evidence": [
            {"passage_id": "p1", "title": "Bihar", "text": "Patna is the capital of Bihar.", "url": "https://en.wikipedia.org/wiki/Bihar",
             "source": "wikipedia"},
            {"passage_id": "p2", "title": "Ranchi", "text": "Ranchi is the capital of the Indian state of Jharkhand.",
             "url": "https://en.wikipedia.org/wiki/Ranchi", "source": "wikipedia"},
        ],
    }],
}


def config(**overrides) -> dict:
    cfg = load_bot_config(str(ROOT / "configs" / "bot.yaml"), env={})
    cfg.update(backoff_initial_s=0.01, backoff_max_s=0.02)
    cfg.update(overrides)
    return cfg


def ok(result) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "result": result})


def text_update(update_id: int, text: str, user_id: int = USER_ID, **extra) -> dict:
    message = {"message_id": 100 + update_id, "chat": {"id": user_id, "type": "private"},
               "from": {"id": user_id, "is_bot": False}, **extra}
    if text is not None:
        message["text"] = text
    return {"update_id": update_id, "message": message}


class FakeTelegram:
    """Answers the Bot API: getUpdates hands out the batches, then reports `exhausted`.
    `first`: {method: [responses]} returned before the normal answers (errors, conflicts)."""

    def __init__(self, batches: list[list[dict]], get_me=None, first: dict | None = None):
        self.batches, self.calls, self.get_me = list(batches), [], get_me
        self.first = {method: list(answers) for method, answers in (first or {}).items()}
        self.exhausted = asyncio.Event()
        self.next_id = 5000

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content or b"{}")
        self.calls.append((method, body))
        if self.first.get(method):
            return self.first[method].pop(0)
        if method == "getMe":
            if self.get_me:
                return self.get_me(request)
            return ok({"username": "verifact_test_bot"})
        if method == "getUpdates":
            if self.batches:
                return ok(self.batches.pop(0))
            self.exhausted.set()
            await asyncio.sleep(0.005)
            return ok([])
        if method in ("sendMessage", "editMessageText"):
            self.next_id += 1
            return ok({"message_id": self.next_id})
        return ok(True)

    def texts(self, method: str) -> list[str]:
        return [body["text"] for m, body in self.calls if m == method]

    def methods(self) -> list[str]:
        return [m for m, _ in self.calls]


class FakeApi:
    def __init__(self, respond=None):
        self.requests, self.active, self.max_active = [], 0, 0
        self.respond = respond or (lambda request: httpx.Response(200, json=API_BODY))

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.01)
            result = self.respond(request)
            return await result if asyncio.iscoroutine(result) else result
        finally:
            self.active -= 1


def make_bot(telegram: FakeTelegram, api: FakeApi, tmp_path: Path, cfg: dict | None = None,
             limiter: UserLimiter | None = None):
    cfg = cfg or config()

    async def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.telegram.test":
            return await telegram(request)
        return await api(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(route))
    bot = Bot(cfg, TelegramClient(TOKEN, http, "https://api.telegram.test"),
              ApiClient("http://api:8000", KEY, http, 5), limiter or UserLimiter(5, 200, salt=b"s"),
              Heartbeat(str(tmp_path / "heartbeat")), cache_hours=24)
    return bot, http


async def drive(bot: Bot, telegram: FakeTelegram) -> None:
    """Run the bot until every batch is handled and every queued check is answered, then stop it."""
    stop = asyncio.Event()
    task = asyncio.create_task(bot.run(stop))
    await asyncio.wait_for(telegram.exhausted.wait(), 5)
    await asyncio.wait_for(bot.queue.join(), 5)
    stop.set()
    await asyncio.wait_for(task, 5)


def run(batches, tmp_path, api=None, **kwargs):
    telegram, api = FakeTelegram(batches), api or FakeApi()

    async def go():
        bot, http = make_bot(telegram, api, tmp_path, **kwargs)
        async with http:
            await drive(bot, telegram)
        return bot

    bot = asyncio.run(go())
    return telegram, api, bot


# ---- the main flow ------------------------------------------------------------------------------
def test_a_text_is_checked_with_the_bots_key_and_the_reply_is_edited_into_the_result(tmp_path):
    telegram, api, _ = run([[text_update(1, SECRET_TEXT)]], tmp_path)
    assert len(api.requests) == 1
    request = api.requests[0]
    assert request.url == "http://api:8000/verify" and request.headers["X-API-Key"] == KEY
    assert json.loads(request.content) == {"text": SECRET_TEXT}
    assert telegram.texts("sendMessage")[0].startswith("Checking…")
    [result] = telegram.texts("editMessageText")
    assert "Supported by the evidence found" in result and "मिले सबूत इसका समर्थन करते हैं" in result
    # The best passage (best_evidence_id), with its source and the CC BY-SA attribution.
    assert "Ranchi — https://en.wikipedia.org/wiki/Ranchi" in result and "Patna" not in result
    assert "Excerpt from Wikipedia, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)" in result
    assert "student project" in result
    assert "0.93" not in result                  # no model scores in a chat reply
    assert "sendChatAction" in telegram.methods()
    edit = next(body for m, body in telegram.calls if m == "editMessageText")
    assert edit["link_preview_options"] == {"is_disabled": True}


def test_offsets_confirm_handled_updates(tmp_path):
    telegram, _, _ = run([[text_update(7, "/start")], [text_update(8, "/help")]], tmp_path)
    offsets = [body.get("offset") for m, body in telegram.calls if m == "getUpdates"]
    assert offsets[:3] == [None, 8, 9]


def test_start_and_help_explain_the_bot_and_privacy(tmp_path):
    telegram, api, _ = run([[text_update(1, "/start"), text_update(2, "/help@verifact_test_bot")]], tmp_path)
    start, help_ = telegram.texts("sendMessage")
    assert start == help_ and not api.requests
    assert "Telegram's servers" in start          # the user's decision: say it passes through Telegram
    assert "24 hours" in start and "The text is never written to disk" in start
    assert "doesn't log your text or your Telegram ID" in start
    # The check log (M4): what is kept, for how long (deploy.sh CHECKS_KEEP), and that the text is not.
    assert "record of each check for up to a year" in start and "can't be turned back into its text" in start
    assert "5 checks a minute and 200 a day" in start and "2000 characters" in start


def test_unknown_command(tmp_path):
    telegram, api, _ = run([[text_update(1, "/delete_everything")]], tmp_path)
    assert telegram.texts("sendMessage") == [fmt.UNKNOWN_COMMAND] and not api.requests


@pytest.mark.parametrize("extra, expected", [
    ({"photo": [{"file_id": "x"}], "caption": SECRET_TEXT}, fmt.CAPTION_REFUSED),
    ({"photo": [{"file_id": "x"}]}, fmt.TEXT_ONLY),
    ({"voice": {"file_id": "x"}}, fmt.TEXT_ONLY),
    ({"sticker": {"file_id": "x"}}, fmt.TEXT_ONLY),
    ({"document": {"file_id": "x"}, "caption": "a file"}, fmt.TEXT_ONLY),
])
def test_media_is_refused_and_never_sent_to_the_api(tmp_path, extra, expected):
    telegram, api, _ = run([[text_update(1, None, **extra)]], tmp_path)
    assert telegram.texts("sendMessage") == [expected] and not api.requests


def test_a_captioned_photo_is_told_to_send_the_text_as_a_normal_message():
    assert "send the text as a normal message" in fmt.CAPTION_REFUSED


def test_group_chats_are_left_without_reading_or_replying(tmp_path):
    update = {"update_id": 1, "message": {"message_id": 5, "chat": {"id": -100, "type": "group"},
                                          "from": {"id": USER_ID}, "text": SECRET_TEXT}}
    telegram, api, _ = run([[update]], tmp_path)
    assert "leaveChat" in telegram.methods() and "sendMessage" not in telegram.methods()
    assert not api.requests


def test_a_message_over_the_limit_is_refused_before_the_api(tmp_path):
    telegram, api, _ = run([[text_update(1, "क" * 2001)]], tmp_path)
    assert not api.requests
    assert telegram.texts("sendMessage") == [fmt.too_long(2000, 2001)]


def test_messages_from_bots_and_empty_texts_are_ignored(tmp_path):
    bot_message = text_update(1, SECRET_TEXT)
    bot_message["message"]["from"]["is_bot"] = True
    telegram, api, _ = run([[bot_message, text_update(2, "   ")]], tmp_path)
    assert not api.requests and "sendMessage" not in telegram.methods()


# ---- limits and fairness ------------------------------------------------------------------------
def test_each_user_is_limited_separately(tmp_path):
    now = [1_000_020.0]
    limiter = UserLimiter(5, 200, clock=lambda: now[0], salt=b"s")
    batch = [text_update(i, f"claim {i}") for i in range(6)] + [text_update(10, "other user", user_id=42)]
    telegram, api, _ = run([batch], tmp_path, limiter=limiter, cfg=config(queue_size=10))
    assert len(api.requests) == 6                 # 5 from the first user, 1 from the second
    refused = [t for t in telegram.texts("sendMessage") if "several checks" in t]
    assert len(refused) == 1 and re.search(r"try again in \d+ s", refused[0])


def test_limiter_windows_and_day_limit():
    now = [86400 * 100 + 30.0]
    limiter = UserLimiter(2, 3, clock=lambda: now[0], salt=b"s")
    assert [limiter.check(1)[0] for _ in range(3)] == [True, True, False]
    allowed, wait, window = limiter.check(1)
    assert (allowed, window) == (False, "minute") and 1 <= wait <= 31
    now[0] += 60
    assert limiter.check(1)[0] is True            # a new minute; 3rd of the day
    now[0] += 60
    allowed, wait, window = limiter.check(1)
    assert (allowed, window) == (False, "day") and wait > 3600
    now[0] = 86400 * 101 + 1                      # the next day
    assert limiter.check(1)[0] is True


def test_user_hash_is_salted_and_not_the_id():
    a, b = UserLimiter(1, 1, salt=b"one"), UserLimiter(1, 1, salt=b"two")
    assert a.tag(USER_ID) != b.tag(USER_ID) and len(a.tag(USER_ID)) == 8
    assert str(USER_ID) not in a.key(USER_ID)
    assert UserLimiter(1, 1).tag(USER_ID) != UserLimiter(1, 1).tag(USER_ID)    # a random salt per start


def test_the_bot_makes_one_api_call_at_a_time_and_refuses_beyond_its_queue(tmp_path):
    release = asyncio.Event()

    async def slow(request):
        await release.wait()
        return httpx.Response(200, json=API_BODY)

    api = FakeApi(slow)
    telegram = FakeTelegram([[text_update(i, f"claim {i}", user_id=1000 + i) for i in range(5)]])

    async def go():
        bot, http = make_bot(telegram, api, tmp_path, cfg=config(queue_size=2))
        async with http:
            stop = asyncio.Event()
            task = asyncio.create_task(bot.run(stop))
            await asyncio.wait_for(telegram.exhausted.wait(), 5)
            replies = telegram.texts("sendMessage")
            release.set()
            await asyncio.wait_for(bot.queue.join(), 5)
            stop.set()
            await task
        return replies

    replies = asyncio.run(go())
    # 1 running + 2 waiting; the other 2 are told the bot is busy.
    assert replies.count(fmt.BUSY) == 2
    assert [t for t in replies if t.startswith("Checking…")] == [
        fmt.checking_text(0, 10), fmt.checking_text(1, 10), fmt.checking_text(2, 10)]
    assert api.max_active == 1 and len(api.requests) == 3


# ---- API problems -------------------------------------------------------------------------------
@pytest.mark.parametrize("respond, expected", [
    (lambda r: httpx.Response(503, headers={"Retry-After": "2"}, json={"detail": "busy"}), "try again in 2 s"),
    (lambda r: httpx.Response(504, json={"detail": "timeout"}), "took too long"),
    (lambda r: httpx.Response(502), "can't be reached"),
    (lambda r: httpx.Response(422, json={"detail": []}), "can't be checked"),
    (lambda r: httpx.Response(429, headers={"Retry-After": "30"}), "too many checks"),
    (lambda r: httpx.Response(500, json={"detail": "x"}), "Something went wrong"),
    (lambda r: httpx.Response(200, text="not json"), "Something went wrong"),
])
def test_api_errors_become_friendly_replies(tmp_path, respond, expected):
    telegram, _, _ = run([[text_update(1, SECRET_TEXT)]], tmp_path, api=FakeApi(respond))
    [reply] = telegram.texts("editMessageText")
    assert expected in reply


@pytest.mark.parametrize("error, expected", [
    (httpx.ConnectError("refused"), "can't be reached"),
    (httpx.ReadTimeout("slow"), "took too long"),
])
def test_api_unreachable_or_slow(tmp_path, error, expected):
    def respond(request):
        raise error

    telegram, _, _ = run([[text_update(1, SECRET_TEXT)]], tmp_path, api=FakeApi(respond))
    assert expected in telegram.texts("editMessageText")[0]


def test_if_the_edit_fails_the_result_is_sent_as_a_new_message(tmp_path):
    gone = httpx.Response(400, json={"ok": False, "error_code": 400, "description": "message to edit not found"})
    telegram = FakeTelegram([[text_update(1, SECRET_TEXT)]], first={"editMessageText": [gone]})

    async def go():
        bot, http = make_bot(telegram, FakeApi(), tmp_path)
        async with http:
            await drive(bot, telegram)

    asyncio.run(go())
    assert any("Supported by the evidence found" in t for t in telegram.texts("sendMessage"))


# ---- Telegram problems: keep going, never exit -------------------------------------------------
def test_telegram_unreachable_backs_off_and_recovers(tmp_path, capsys):
    bot_logs.setup("INFO")
    failures = [3]

    def get_me(request):
        if failures[0]:
            failures[0] -= 1
            raise httpx.ConnectError(f"cannot connect to {request.url}")     # the URL holds the token
        return ok({"username": "verifact_test_bot"})

    telegram = FakeTelegram([[text_update(1, "/start")]], get_me=get_me)

    async def go():
        bot, http = make_bot(telegram, FakeApi(), tmp_path)
        async with http:
            await drive(bot, telegram)

    asyncio.run(go())
    out = capsys.readouterr().out
    events = [json.loads(line)["event"] for line in out.splitlines() if line.startswith("{")]
    assert events.count("telegram_unreachable") == 3
    assert "telegram_reachable_again" in events and "bot_started" in events
    assert TOKEN not in out and (tmp_path / "heartbeat").exists()


def test_a_poll_error_backs_off_and_a_conflict_is_logged(tmp_path, capsys):
    bot_logs.setup("INFO")
    conflict = httpx.Response(409, json={"ok": False, "error_code": 409, "description": "Conflict"})
    telegram = FakeTelegram([], first={"getUpdates": [conflict, httpx.Response(502, text="bad gateway")]})

    async def go():
        bot, http = make_bot(telegram, FakeApi(), tmp_path)
        async with http:
            await drive(bot, telegram)

    asyncio.run(go())
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert "telegram_conflict" in events and "telegram_unreachable" in events


def test_a_rejected_token_stops_the_bot(tmp_path):
    telegram = FakeTelegram([], get_me=lambda r: httpx.Response(401, json={"ok": False, "error_code": 401}))

    async def go():
        bot, http = make_bot(telegram, FakeApi(), tmp_path)
        async with http:
            await bot.run(asyncio.Event())

    with pytest.raises(TokenRejected):
        asyncio.run(go())


def test_telegram_errors_keep_the_code_and_retry_after_but_not_the_url():
    async def go():
        transport = httpx.MockTransport(lambda r: httpx.Response(
            429, json={"ok": False, "error_code": 429, "description": "Too Many Requests: retry after 7",
                       "parameters": {"retry_after": 7}}))
        async with httpx.AsyncClient(transport=transport) as http:
            client = TelegramClient(TOKEN, http, "https://api.telegram.test")
            assert TOKEN not in repr(client)
            await client.send_message(1, "x")

    with pytest.raises(TelegramError) as caught:
        asyncio.run(go())
    assert (caught.value.status, caught.value.retry_after) == (429, 7) and TOKEN not in str(caught.value)


def test_one_failing_update_is_skipped_and_the_bot_keeps_going(tmp_path, monkeypatch, capsys):
    bot_logs.setup("INFO")
    calls = [0]
    real = fmt.start_text

    def flaky(cfg, hours):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError(SECRET_TEXT)
        return real(cfg, hours)

    monkeypatch.setattr(fmt, "start_text", flaky)
    telegram, _, _ = run([[text_update(1, "/start"), text_update(2, "/start")]], tmp_path)
    out = capsys.readouterr().out
    assert len(telegram.texts("sendMessage")) == 1
    assert '"event": "update_failed"' in out and '"error": "RuntimeError"' in out and SECRET_TEXT not in out


def test_a_crashed_worker_stops_the_bot(tmp_path, monkeypatch):
    async def broken(self):
        raise RuntimeError("bug")

    monkeypatch.setattr(Bot, "work", broken)
    telegram = FakeTelegram([[], []])

    async def go():
        bot, http = make_bot(telegram, FakeApi(), tmp_path)
        async with http:
            await bot.run(asyncio.Event())

    with pytest.raises(WorkerCrashed):
        asyncio.run(go())


def test_stopping_tells_waiting_users_to_send_again(tmp_path):
    never = asyncio.Event()

    async def hang(request):
        await never.wait()

    telegram = FakeTelegram([[text_update(1, "a", user_id=1), text_update(2, "b", user_id=2)]])

    async def go():
        bot, http = make_bot(telegram, FakeApi(hang), tmp_path)
        async with http:
            stop = asyncio.Event()
            task = asyncio.create_task(bot.run(stop))
            await asyncio.wait_for(telegram.exhausted.wait(), 5)
            stop.set()
            await asyncio.wait_for(task, 10)

    asyncio.run(go())
    assert telegram.texts("editMessageText") == [fmt.RESTARTING, fmt.RESTARTING]


# ---- privacy of the logs ------------------------------------------------------------------------
def test_logs_hold_no_text_no_raw_ids_no_token_and_no_key(tmp_path, capsys):
    bot_logs.setup("INFO")
    logging.getLogger("httpx").info("HTTP Request: POST https://api.telegram.org/bot%s/getMe", TOKEN)
    run([[text_update(1, SECRET_TEXT), text_update(2, None, photo=[{}], caption=SECRET_TEXT),
          text_update(3, "x" * 2001), text_update(4, "/start")]], tmp_path)
    out = capsys.readouterr()
    logged = out.out + out.err
    lines = [json.loads(line) for line in out.out.splitlines() if line.startswith("{")]
    assert {"check_done", "not_text", "too_long", "command"} <= {line["event"] for line in lines}
    for secret in (SECRET_TEXT, "Jharkhand", TOKEN, KEY, str(USER_ID), "Ranchi"):
        assert secret not in logged
    done = next(line for line in lines if line["event"] == "check_done")
    assert re.fullmatch(r"[0-9a-f]{8}", done["user"]) and done["verdict"] == "TRUE" and "dropped_fields" not in done


def test_http_library_logs_are_cut_off_and_the_excepthook_prints_only_the_type(capsys):
    bot_logs.setup("INFO")
    for name in ("httpx", "httpcore"):
        logger = logging.getLogger(name)
        assert logger.propagate is False and not logger.isEnabledFor(logging.ERROR)
    try:
        raise httpx.ConnectError(f"https://api.telegram.org/bot{TOKEN}/getUpdates")
    except httpx.ConnectError as error:
        bot_logs.safe_excepthook(type(error), error, error.__traceback__)
    err = capsys.readouterr().err
    assert "ConnectError" in err and TOKEN not in err


def test_the_bot_log_formatter_keeps_only_its_own_fields():
    stream = io.StringIO()
    bot_logs.configure_logging("INFO", stream, allowed=bot_logs.ALLOWED_FIELDS)
    bot_logs.event(logging.getLogger("verifact.bot"), "x", user="abcd1234", text=SECRET_TEXT, chat_id=CHAT_ID)
    line = json.loads(stream.getvalue())
    assert line["user"] == "abcd1234" and line["dropped_fields"] == ["chat_id", "text"]
    assert SECRET_TEXT not in stream.getvalue()


# ---- configuration, secrets, health, start-up ---------------------------------------------------
def test_the_shipped_config_is_valid_and_matches_the_server():
    cfg = load_bot_config(str(ROOT / "configs" / "bot.yaml"), env={})
    serving = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    assert cfg["cache_hours"] * 3600 == serving["cache"]["ttl_s"]       # the /start privacy note
    assert cfg["max_chars"] == serving["api"]["max_chars"]
    assert cfg["api_timeout_s"] > serving["serving"]["request_timeout_s"]   # the API's 504 arrives first
    compose = (ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    limits = cfg["user_limits"]
    assert f"api.rate_limits.anonymous=[{limits['per_minute']}/minute, {limits['per_day']}/day]" in compose
    assert cfg["api_url"] == "http://api:8000" and cfg["heartbeat_path"].startswith("/tmp/")


@pytest.mark.parametrize("override, message", [
    ("bot.queue_size=0", "queue_size"),
    ("bot.user_limits.per_minute=0", "per_minute"),
    ("bot.heartbeat_stale_s=100", "heartbeat_stale_s"),
    ("bot.api_url=", "api_url"),
])
def test_bad_config_is_refused(override, message):
    with pytest.raises(ConfigError, match=message):
        load_bot_config(str(ROOT / "configs" / "bot.yaml"), env={"VERIFACT_BOT_SET": override})


def test_secrets_are_read_from_files_and_errors_never_show_the_value(tmp_path):
    good = tmp_path / "token"
    good.write_text(TOKEN + "\n", encoding="utf-8")
    assert read_secret(str(good), "telegram_bot_token", TOKEN_SHAPE) == TOKEN
    cases = {"missing": tmp_path / "nope", "empty": tmp_path / "empty", "malformed": tmp_path / "bad"}
    cases["empty"].write_text("  \n", encoding="utf-8")
    cases["malformed"].write_text("hf_notatelegramtoken", encoding="utf-8")
    for reason, path in cases.items():
        with pytest.raises(SecretError) as caught:
            read_secret(str(path), "telegram_bot_token", TOKEN_SHAPE)
        assert caught.value.reason == reason and "hf_notatelegramtoken" not in str(caught.value)


def test_start_up_exits_2_on_a_missing_secret_and_names_only_the_secret(tmp_path, monkeypatch, capsys):
    key = tmp_path / "key"
    key.write_text(KEY, encoding="utf-8")
    monkeypatch.setenv("VERIFACT_BOT_CONFIG", str(ROOT / "configs" / "bot.yaml"))
    monkeypatch.setenv("VERIFACT_BOT_SET", f"bot.token_file={tmp_path / 'missing'};bot.api_key_file={key}")
    assert bot_main() == 2
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["event"] == "secret_invalid" and line["secret"] == "telegram_bot_token" and line["error"] == "missing"
    monkeypatch.setenv("VERIFACT_BOT_SET", "bot.queue_size=-1")
    assert bot_main() == 2
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["event"] == "config_invalid"


def test_health_follows_the_heartbeat(tmp_path, monkeypatch):
    beat = tmp_path / "hb"
    monkeypatch.setenv("VERIFACT_BOT_CONFIG", str(ROOT / "configs" / "bot.yaml"))
    monkeypatch.setenv("VERIFACT_BOT_SET", f"bot.heartbeat_path={beat}")
    assert health_main() == 1                            # no heartbeat yet
    Heartbeat(str(beat)).beat()
    assert health_main() == 0 and heartbeat_age(str(beat)) < 5
    old = time.time() - 181
    os.utime(beat, (old, old))
    assert health_main() == 1                            # stale: the loop is stuck


# ---- reply formatting ---------------------------------------------------------------------------
def test_every_verdict_and_label_has_wording():
    aggregate = (ROOT / "src" / "verifact" / "pipeline" / "aggregate.py").read_text(encoding="utf-8")
    verdicts = set(re.findall(r'MessageVerdict\("([A-Z ]+)"', aggregate))
    assert verdicts and verdicts <= set(fmt.VERDICTS)
    assert set(fmt.CLAIM_LABELS) == set(NLI_LABELS)
    web = (ROOT / "web" / "assets" / "logic.js").read_text(encoding="utf-8")
    for _, english, hindi in fmt.VERDICTS.values():      # the same words as the web page
        assert english in web and hindi in web


def test_long_results_fit_telegrams_limit_in_utf16_units():
    evidence = [{"passage_id": "p", "title": "😀" * 200, "text": "😀" * 3000, "url": "https://x.test/", "source": "wikipedia"}]
    claims = [{"claim": "😀" * 2000, "label": "REFUTES", "best_evidence_id": "p", "evidence": evidence}] * 12
    text = fmt.result_text({"verdict": "FALSE", "claims": claims}, max_claims=5, snippet_chars=280)
    assert fmt.utf16_len(text) <= fmt.TELEGRAM_MAX
    assert "7 more claims" in text and "student project" in text
    assert fmt.utf16_len("😀") == 2 and fmt.utf16_len("क") == 1


def test_no_claims_and_unsafe_links():
    text = fmt.result_text({"verdict": "UNVERIFIED", "claims": [], "note": "no relevant evidence found"}, 5, 280)
    assert "couldn't find a checkable claim" in text and "no relevant evidence found" in text
    claim = {"claim": "c", "label": "NOT ENOUGH INFO", "evidence": [
        {"passage_id": "p", "title": "T", "text": "t", "url": "javascript:alert(1)", "source": "demo"}]}
    text = fmt.result_text({"verdict": "UNVERIFIED", "claims": [claim]}, 5, 280)
    assert "javascript:" not in text and "Source: T" in text and "Demo passage" in text


def test_the_bot_package_imports_no_server_libraries():
    source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "verifact" / "bot").glob("*.py"))
    for heavy in ("torch", "fastapi", "transformers", "pydantic", "redis", "numpy"):
        assert not re.search(rf"^\s*(import|from) {heavy}\b", source, re.M)
    assert not re.search(r"^from \.\.(?!config|labels|api\.logs)", source, re.M)


# ---- feedback buttons (M4, PR B) ---------------------------------------------------------------
CHECK_ID = "AbCdEfGhIjKlMnOpQrStUv"
RATEABLE = {**API_BODY, "check_id": CHECK_ID}


def button_update(update_id: int, data: str, chat_type: str = "private", user_id: int = USER_ID) -> dict:
    return {"update_id": update_id, "callback_query": {
        "id": f"cb{update_id}", "data": data, "from": {"id": user_id, "is_bot": False},
        "message": {"message_id": 5001, "chat": {"id": user_id, "type": chat_type}}}}


def feedback_api(status: int = 200):
    def respond(request):
        if request.url.path == "/feedback":
            return httpx.Response(status, json={"request_id": "r", "saved": True} if status == 200 else {"detail": "x"})
        return httpx.Response(200, json=RATEABLE)
    return FakeApi(respond)


def votes(api: FakeApi) -> list[dict]:
    return [json.loads(r.content) for r in api.requests if r.url.path == "/feedback"]


def calls(telegram: FakeTelegram, method: str) -> list[dict]:
    return [body for m, body in telegram.calls if m == method]


def test_a_rateable_result_gets_buttons_and_the_consent_line(tmp_path):
    telegram, _, _ = run([[text_update(1, SECRET_TEXT)]], tmp_path, api=feedback_api())
    [edit] = calls(telegram, "editMessageText")
    assert edit["reply_markup"] == fmt.feedback_keyboard(CHECK_ID)
    assert "180 days" in edit["text"] and "Telegram ID is not saved" in edit["text"]


def test_without_a_check_id_there_are_no_buttons_and_no_consent_line(tmp_path):
    telegram, _, _ = run([[text_update(1, SECRET_TEXT)]], tmp_path)
    [edit] = calls(telegram, "editMessageText")
    assert "reply_markup" not in edit and "180 days" not in edit["text"]


def test_thumbs_up_is_saved_with_the_bots_key_and_the_buttons_go(tmp_path):
    telegram, api, _ = run([[button_update(1, f"fb:u:{CHECK_ID}")]], tmp_path, api=feedback_api())
    assert votes(api) == [{"check_id": CHECK_ID, "rating": "up"}]
    assert api.requests[0].headers["X-API-Key"] == KEY and api.requests[0].url == "http://api:8000/feedback"
    assert calls(telegram, "answerCallbackQuery") == [{"callback_query_id": "cb1", "text": fmt.FEEDBACK_SAVED}]
    assert calls(telegram, "editMessageReplyMarkup") == [
        {"chat_id": CHAT_ID, "message_id": 5001, "reply_markup": {"inline_keyboard": []}}]


def test_thumbs_down_asks_for_a_reason_and_the_reason_replaces_the_vote(tmp_path):
    batches = [[button_update(1, f"fb:d:{CHECK_ID}")], [button_update(2, f"fb:r:c:{CHECK_ID}")]]
    telegram, api, _ = run(batches, tmp_path, api=feedback_api())
    assert votes(api) == [{"check_id": CHECK_ID, "rating": "down"},
                          {"check_id": CHECK_ID, "rating": "down", "reason": "claim_wrong"}]
    first, second = calls(telegram, "editMessageReplyMarkup")
    assert first["reply_markup"] == fmt.reason_keyboard(CHECK_ID) and second["reply_markup"] == {"inline_keyboard": []}
    assert [a["text"] for a in calls(telegram, "answerCallbackQuery")] == [fmt.FEEDBACK_ASK_REASON, fmt.FEEDBACK_SAVED]


@pytest.mark.parametrize("status, answer, buttons_removed", [
    (404, fmt.FEEDBACK_EXPIRED, True),            # too old: nothing to retry
    (503, fmt.FEEDBACK_UNAVAILABLE, False),       # the database is down: keep the buttons for later
    (429, fmt.FEEDBACK_LIMITED, False),
    (500, fmt.FEEDBACK_FAILED, False),
])
def test_a_vote_that_was_not_saved_says_so(tmp_path, status, answer, buttons_removed):
    telegram, _, _ = run([[button_update(1, f"fb:u:{CHECK_ID}")]], tmp_path, api=feedback_api(status))
    assert calls(telegram, "answerCallbackQuery") == [{"callback_query_id": "cb1", "text": answer}]
    assert bool(calls(telegram, "editMessageReplyMarkup")) is buttons_removed


@pytest.mark.parametrize("update", [
    button_update(1, "fb:u:short"), button_update(1, "something-else"), button_update(1, f"fb:r:z:{CHECK_ID}"),
    button_update(1, f"fb:u:{CHECK_ID}", chat_type="group"),
])
def test_odd_or_group_buttons_never_reach_the_api_but_are_answered(tmp_path, update):
    telegram, api, _ = run([[update]], tmp_path, api=feedback_api())
    assert votes(api) == []
    assert calls(telegram, "answerCallbackQuery") == [{"callback_query_id": "cb1"}]


def test_button_presses_have_their_own_per_user_limit(tmp_path):
    cfg = config(callback_limits={"per_minute": 2, "per_day": 200})
    batches = [[button_update(i, f"fb:u:{CHECK_ID}") for i in range(1, 4)]]
    telegram, api, _ = run(batches, tmp_path, api=feedback_api(), cfg=cfg)
    assert len(votes(api)) == 2
    assert calls(telegram, "answerCallbackQuery")[-1]["text"] == fmt.FEEDBACK_LIMITED


def test_every_button_fits_telegrams_64_byte_limit():
    buttons = [b for row in fmt.feedback_keyboard(CHECK_ID)["inline_keyboard"] + fmt.reason_keyboard(CHECK_ID)[
        "inline_keyboard"] for b in row]
    assert len(buttons) == 2 + len(fmt.REASONS)
    for button in buttons:
        assert len(button["callback_data"].encode()) <= 64 and fmt.parse_callback(button["callback_data"])
    from verifact.store.feedback import REASONS
    assert {reason for reason, _ in fmt.REASONS.values()} == set(REASONS)


def test_the_bot_asks_telegram_for_button_presses(tmp_path):
    telegram, _, _ = run([[]], tmp_path)
    assert calls(telegram, "getUpdates")[0]["allowed_updates"] == ["message", "callback_query"]


def test_the_feedback_promise_matches_the_server_and_the_web_page():
    cfg = load_bot_config(str(ROOT / "configs" / "bot.yaml"), env={})
    serving = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    assert cfg["feedback_hours"] * 3600 == serving["feedback"]["pending_ttl_s"]
    assert f"{cfg['feedback_hours']} hours" in fmt.start_text(cfg, 24)
    page = " ".join((ROOT / "web" / "index.html").read_text(encoding="utf-8").split())
    deploy = (ROOT / "deploy" / "deploy.sh").read_text(encoding="utf-8")
    assert 'FEEDBACK_TEXT_KEEP="${FEEDBACK_TEXT_KEEP:-180 days}"' in deploy
    for text in (fmt.RATE_CONSENT, fmt.start_text(cfg, 24), page):
        assert "180 days" in text


def test_every_consent_text_names_the_training_exception():
    # "Up to 180 days" alone would be untrue: claims accepted in review may be kept as training examples.
    # The short lines next to the buttons say so in the same sentence; the longer notes in their own.
    cfg = load_bot_config(str(ROOT / "configs" / "bot.yaml"), env={})
    page = " ".join((ROOT / "web" / "index.html").read_text(encoding="utf-8").split())
    block = page[page.index('id="feedback"'):page.index('id="feedback-more"')]
    consent = block[block.index("Rating saves"):]          # the paragraph after the buttons (they have Hindi too)
    english, hindi = consent.split('<span class="hi" lang="hi">', 1)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    short = {"bot button line": fmt.RATE_CONSENT, "page button line (English)": english}
    long = {"bot /start": fmt.start_text(cfg, 24), "page 'Your data' note": page[page.index("Your data"):],
            "README Privacy": readme[readme.index("## Privacy"):readme.index("## Acknowledgements")]}
    for name, text in short.items():
        assert "180 days (longer only if picked as a training example)" in text, name
    for name, text in long.items():
        assert "180 days" in text and "training example" in text, name
    # The Hindi line says what the English one does: claims, result, rating, comment, 180 days, the exception.
    for words in ("दावे", "नतीजा", "आपकी रेटिंग", "आपकी टिप्पणी", "180 दिनों", "ट्रेनिंग उदाहरण", "IP पता"):
        assert words in hindi, words


def test_feedback_logs_hold_no_check_id_and_no_raw_user_id(tmp_path, capsys):
    bot_logs.setup("INFO")
    run([[button_update(1, f"fb:d:{CHECK_ID}")]], tmp_path, api=feedback_api())
    out = capsys.readouterr().out
    line = next(json.loads(x) for x in out.splitlines() if '"feedback"' in x)
    assert (line["rating"], line["kind"], line["status"]) == ("down", "ok", 200)
    assert CHECK_ID not in out and str(USER_ID) not in out
