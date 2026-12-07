"""A small Telegram Bot API client (https://core.telegram.org/bots/api), over httpx.

Only the calls the bot needs. Errors keep Telegram's error code and retry_after, never the URL or
Telegram's text: the URL holds the token. httpx's own exceptions (network failures) are left to the
caller, which logs only their type.
"""

from __future__ import annotations

import httpx

# getUpdates' HTTP timeout = the long-poll hold + this, so a quiet poll is never mistaken for a failure.
POLL_GRACE_S = 15


class TelegramError(Exception):
    """Telegram answered ok=false. `status` is Telegram's error_code; `retry_after` is set on 429."""

    def __init__(self, status: int, retry_after: int | None = None):
        super().__init__(f"Telegram error {status}")
        self.status, self.retry_after = status, retry_after


class TokenRejected(TelegramError):
    """401/404: the token is wrong or revoked. A configuration fault: the bot exits."""


class TelegramClient:
    def __init__(self, token: str, http: httpx.AsyncClient, base_url: str = "https://api.telegram.org"):
        self._prefix = f"{base_url.rstrip('/')}/bot{token}/"
        self._http = http

    def __repr__(self) -> str:          # never show the token, e.g. in a debugger or an error report
        return "TelegramClient(<token hidden>)"

    async def call(self, method: str, payload: dict | None = None, timeout: float = 15) -> object:
        response = await self._http.post(self._prefix + method, json=payload or {}, timeout=timeout)
        try:
            body = response.json()
        except ValueError:
            body = {}
        if isinstance(body, dict) and body.get("ok"):
            return body.get("result")
        status = int(body.get("error_code") or response.status_code) if isinstance(body, dict) else response.status_code
        if status in (401, 404):
            raise TokenRejected(status)
        retry_after = (body.get("parameters") or {}).get("retry_after") if isinstance(body, dict) else None
        raise TelegramError(status, int(retry_after) if retry_after else None)

    async def get_me(self) -> dict:
        return await self.call("getMe")

    async def get_updates(self, offset: int | None, timeout: int) -> list[dict]:
        # callback_query: the 👍/👎 buttons under a result (M4). Nothing else is asked for.
        payload = {"timeout": timeout, "allowed_updates": ["message", "callback_query"]}
        if offset is not None:
            payload["offset"] = offset
        return await self.call("getUpdates", payload, timeout=timeout + POLL_GRACE_S)

    async def send_message(self, chat_id: int, text: str, reply_to: int | None = None,
                           reply_markup: dict | None = None) -> dict:
        payload = {"chat_id": chat_id, "text": text, "link_preview_options": {"is_disabled": True}}
        if reply_to is not None:
            payload["reply_parameters"] = {"message_id": reply_to, "allow_sending_without_reply": True}
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return await self.call("sendMessage", payload)

    async def edit_message(self, chat_id: int, message_id: int, text: str, reply_markup: dict | None = None) -> dict:
        payload = {"chat_id": chat_id, "message_id": message_id, "text": text,
                   "link_preview_options": {"is_disabled": True}}
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return await self.call("editMessageText", payload)

    async def edit_reply_markup(self, chat_id: int, message_id: int, reply_markup: dict) -> dict:
        """Replace the buttons under a message ({"inline_keyboard": []} removes them)."""
        return await self.call("editMessageReplyMarkup", {"chat_id": chat_id, "message_id": message_id,
                                                          "reply_markup": reply_markup})

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None:
        """Every button press must be answered, or the user's app shows a spinner for a while."""
        payload = {"callback_query_id": callback_id}
        if text:
            payload["text"] = text
        await self.call("answerCallbackQuery", payload)

    async def send_typing(self, chat_id: int) -> None:
        await self.call("sendChatAction", {"chat_id": chat_id, "action": "typing"})

    async def leave_chat(self, chat_id: int) -> None:
        await self.call("leaveChat", {"chat_id": chat_id})
