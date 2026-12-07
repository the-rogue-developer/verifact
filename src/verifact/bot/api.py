"""The bot's client for the VeriFact API: POST /verify and POST /feedback over the private network, with
the bot's API key.

Every outcome becomes an ApiResult, never an exception, so the reply to the user and the log line are
decided in one place (format.py / app.py). `kind` is one of:
  ok        the check finished (body is the API's response)
  busy      503: the API's queue is full or the models are still loading (retry_after from the API)
  limited   429: the bot's own API key is over its limit (should not happen: see configs/bot.yaml)
  slow      504, or no answer within api_timeout_s
  down      the API can't be reached (connection refused, DNS, 502 from a proxy)
  rejected  413/422: the API refused the text (too long or empty after cleaning)
  error     anything else (500, an unreadable body)
For /feedback also:
  expired   404: the check is unknown or more than 24 hours old
  unavailable  503: the vote can't be stored right now (nothing was stored)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx


@dataclass
class ApiResult:
    kind: str
    body: dict | None = None
    status: int | None = None
    retry_after: int | None = None
    api_ms: int = 0


def retry_after_seconds(value: str | None) -> int | None:
    """The API sends whole seconds (src/verifact/api/app.py); anything else is ignored."""
    if value and value.strip().isdigit():
        return max(1, int(value.strip()))
    return None


class ApiClient:
    def __init__(self, base_url: str, api_key: str, http: httpx.AsyncClient, timeout_s: float,
                 feedback_timeout_s: float = 10.0):
        self._url = base_url.rstrip("/") + "/verify"
        self._feedback_url = base_url.rstrip("/") + "/feedback"
        self._headers = {"X-API-Key": api_key, "Content-Type": "application/json"}
        self._http, self._timeout, self._feedback_timeout = http, timeout_s, feedback_timeout_s

    def __repr__(self) -> str:
        return "ApiClient(<key hidden>)"

    async def verify(self, text: str) -> ApiResult:
        started = time.monotonic()
        try:
            response = await self._http.post(self._url, json={"text": text}, headers=self._headers,
                                             timeout=self._timeout)
        except httpx.TimeoutException:
            return ApiResult("slow", api_ms=_ms(started))
        except httpx.HTTPError:
            return ApiResult("down", api_ms=_ms(started))
        ms, status = _ms(started), response.status_code
        if status == 200:
            try:
                body = response.json()
            except ValueError:
                return ApiResult("error", status=status, api_ms=ms)
            if not isinstance(body, dict) or "verdict" not in body:
                return ApiResult("error", status=status, api_ms=ms)
            return ApiResult("ok", body=body, status=status, api_ms=ms)
        retry_after = retry_after_seconds(response.headers.get("Retry-After"))
        kind = {503: "busy", 429: "limited", 504: "slow", 502: "down", 413: "rejected", 422: "rejected"}.get(status, "error")
        return ApiResult(kind, status=status, retry_after=retry_after, api_ms=ms)


    async def feedback(self, check_id: str, rating: str, reason: str | None = None) -> ApiResult:
        """One vote. No comment: the bot asks for none (docs/plans/m4.md, question 6)."""
        started = time.monotonic()
        body = {"check_id": check_id, "rating": rating}
        if reason:
            body["reason"] = reason
        try:
            response = await self._http.post(self._feedback_url, json=body, headers=self._headers,
                                             timeout=self._feedback_timeout)
        except httpx.TimeoutException:
            return ApiResult("slow", api_ms=_ms(started))
        except httpx.HTTPError:
            return ApiResult("down", api_ms=_ms(started))
        status = response.status_code
        kind = {200: "ok", 404: "expired", 503: "unavailable", 429: "limited", 422: "rejected",
                502: "down", 504: "slow"}.get(status, "error")
        return ApiResult(kind, status=status, retry_after=retry_after_seconds(response.headers.get("Retry-After")),
                         api_ms=_ms(started))


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)
