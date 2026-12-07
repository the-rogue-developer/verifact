"""Every text the bot sends. Plain text (no Markdown/HTML parse mode): evidence comes from the corpus and
claims from the user, so nothing in them can be read as formatting, and nothing needs escaping.

Telegram's limit is 4,096 characters, counted in UTF-16 code units (an emoji counts 2), so replies are
measured that way and shortened to fit. Model scores are not shown: a chat message has no collapsed
"details" part like the web page, and the scores are not probabilities.
"""

from __future__ import annotations

from ..labels import NEI, REFUTES, SUPPORTS

TELEGRAM_MAX = 4096
LICENCE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
PAGE_URL = "https://verifact-ritikesh.duckdns.org/"
REPO_URL = "https://github.com/the-rogue-developer/verifact"
CLAIM_CHARS = 300                 # a claim is usually one sentence; a long one is cut in the reply only

# Message verdicts (src/verifact/pipeline/aggregate.py): the same wording as the web page (web/assets/logic.js).
VERDICTS = {
    "TRUE": ("✅", "Supported by the evidence found", "मिले सबूत इसका समर्थन करते हैं"),
    "FALSE": ("❌", "Contradicted by the evidence found", "मिले सबूत इसका खंडन करते हैं"),
    "PARTLY VERIFIED": ("◐", "Partly supported by the evidence found", "आंशिक रूप से समर्थित"),
    "UNVERIFIED": ("❔", "Not enough evidence to decide", "तय करने के लिए पर्याप्त सबूत नहीं"),
}
CLAIM_LABELS = {SUPPORTS: "Supported", REFUTES: "Contradicted", NEI: "Not enough evidence"}

DISCLAIMER = ("VeriFact is a student project (BIT Mesra) and can be wrong. It only knows a small set of "
              "Wikipedia passages, so read the evidence yourself before sharing.")

# Feedback (M4): the consent line under a result that can be rated, and the buttons. Same promise as the
# web page's consent line (web/index.html); tests/test_bot.py checks both say 180 days and name the one
# exception (claims accepted in review may be kept longer, as training examples).
RATE_CONSENT = ("Was this right? Tap 👍 or 👎. Rating saves the claims found in your message (phone numbers, "
                "emails, links, @handles and ID numbers removed) and the result for up to 180 days (longer only "
                "if picked as a training example), to improve VeriFact. Your Telegram ID is not saved.")
# callback_data must fit 64 bytes: "fb:r:c:" + the 22-character check_id = 29.
REASONS = {"v": ("wrong_verdict", "The verdict is wrong"), "c": ("claim_wrong", "A claim was checked wrongly"),
           "e": ("evidence_not_relevant", "The evidence doesn't fit"),
           "s": ("claims_split_wrong", "The claims were split wrongly"), "o": ("outdated", "It's outdated"),
           "x": ("other", "Something else")}
FEEDBACK_SAVED = "Thanks, your rating is saved."
FEEDBACK_ASK_REASON = "Thanks, saved. What was wrong? (optional)"
FEEDBACK_EXPIRED = "This result is more than 24 hours old. Send the message again to rate it."
FEEDBACK_UNAVAILABLE = "Your rating can't be saved right now (nothing was stored). Please try again later."
FEEDBACK_LIMITED = "Too many ratings in a short time. Please wait a minute."
FEEDBACK_FAILED = "Something went wrong; your rating was not saved. Please try again later."


def feedback_keyboard(check_id: str) -> dict:
    return {"inline_keyboard": [[{"text": "👍 Right", "callback_data": f"fb:u:{check_id}"},
                                 {"text": "👎 Wrong", "callback_data": f"fb:d:{check_id}"}]]}


def reason_keyboard(check_id: str) -> dict:
    buttons = [{"text": label, "callback_data": f"fb:r:{code}:{check_id}"} for code, (_, label) in REASONS.items()]
    return {"inline_keyboard": [buttons[i:i + 2] for i in range(0, len(buttons), 2)]}


NO_KEYBOARD = {"inline_keyboard": []}


def parse_callback(data: object) -> tuple[str, str, str | None] | None:
    """'fb:u:<id>' -> ("up", id, None); 'fb:d:<id>' -> ("down", id, None); 'fb:r:<code>:<id>' ->
    ("down", id, reason). Anything else (an old or forged button) -> None."""
    parts = data.split(":") if isinstance(data, str) else []
    if len(parts) == 3 and parts[0] == "fb" and parts[1] in ("u", "d"):
        rating, check_id, reason = ("up" if parts[1] == "u" else "down"), parts[2], None
    elif len(parts) == 4 and parts[0] == "fb" and parts[1] == "r" and parts[2] in REASONS:
        rating, check_id, reason = "down", parts[3], REASONS[parts[2]][0]
    else:
        return None
    if len(check_id) != 22 or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                                  for c in check_id):
        return None
    return rating, check_id, reason


def feedback_answer(kind: str) -> str:
    return {"expired": FEEDBACK_EXPIRED, "unavailable": FEEDBACK_UNAVAILABLE,
            "limited": FEEDBACK_LIMITED}.get(kind, FEEDBACK_FAILED)


def start_text(cfg: dict, cache_hours: int) -> str:
    limits = cfg["user_limits"]
    return "\n".join([
        "VeriFact checks a claim against evidence (English, Hindi or Hinglish).",
        "",
        "Send me a message, or forward one, and I'll reply with a verdict for each claim in it and the "
        "evidence passages I found, with their sources.",
        "",
        f"• Text only, up to {cfg['max_chars']} characters. Checks take about {cfg['seconds_per_check']} s.",
        f"• Up to {limits['per_minute']} checks a minute and {limits['per_day']} a day per person.",
        "",
        "Privacy",
        "• Your messages pass through Telegram's servers (Telegram's own privacy policy applies) and are "
        "sent to the VeriFact server to be checked.",
        "• The bot doesn't log your text or your Telegram ID: its logs only hold a random code that "
        "changes every time the bot restarts.",
        f"• The claims found in your message and the result are kept in the server's memory for up to "
        f"{cache_hours} hours, so the same message gets an instant answer, then dropped. The text is never "
        "written to disk.",
        "• For statistics, the server keeps a record of each check for up to a year: the time, the "
        "result, each claim's label, the IDs of the evidence passages, and a fingerprint of the message "
        "that can't be turned back into its text. Never the text itself or your Telegram ID.",
        "• Only if you rate a result (👍/👎): the claims found in your message, with phone numbers, emails, "
        "links, @handles and ID numbers (Aadhaar, PAN, UPI) removed, are saved with the result and your "
        "rating for up to 180 days, so the project's author can review mistakes and improve VeriFact. "
        "Claims accepted in that review may be kept as training examples. Your Telegram ID is not saved, "
        "and you can rate a result for 24 hours.",
        "• The chat itself stays in Telegram; you can delete it at any time.",
        "",
        DISCLAIMER,
        f"Web page: {PAGE_URL}",
        f"Source code: {REPO_URL}",
    ])


def checking_text(ahead: int, seconds_per_check: int) -> str:
    if ahead <= 0:
        return f"Checking… (about {seconds_per_check} s)"
    return (f"Checking… {ahead} {'check is' if ahead == 1 else 'checks are'} ahead of yours "
            f"(about {(ahead + 1) * seconds_per_check} s)")


TEXT_ONLY = "Only text messages can be checked for now (not photos, videos, voice messages or files)."
CAPTION_REFUSED = ("I can't check photos yet, including their captions. To check the caption, "
                   "send the text as a normal message.")
UNKNOWN_COMMAND = "I don't know that command. Send /help, or just send the text you want to check."
BUSY = "Too many checks are waiting right now. Please try again in a minute."
RESTARTING = "The bot is restarting, so this check was stopped. Please send your message again in a minute."


def too_long(max_chars: int, length: int) -> str:
    return f"This message has {length} characters; I can check at most {max_chars}. Please shorten it."


def rate_limited(window: str, seconds: int) -> str:
    if window == "day":
        hours = max(1, round(seconds / 3600))
        return f"You've reached today's limit of checks. Please try again in about {hours} h."
    return f"You've sent several checks in a short time. Please try again in {seconds} s."


def api_problem(kind: str, retry_after: int | None) -> str:
    if kind == "busy":
        return f"The server is busy with other checks. Please try again in {retry_after or 10} s."
    if kind == "slow":
        return ("The check took too long. Checks usually take 8–10 s, but the first ones after a restart "
                "can be slower. Please try again.")
    if kind == "down":
        return "The VeriFact server can't be reached right now (maybe restarting). Please try again in a minute."
    if kind == "rejected":
        return "This message can't be checked (empty after cleaning, or too long). Please send plain text."
    if kind == "limited":
        return "The bot has made too many checks for now. Please try again later."
    return "Something went wrong on the server. Please try again later."


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _cut(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _evidence_lines(evidence: dict, snippet_chars: int) -> list[str]:
    title = _cut(evidence.get("title") or "Untitled passage", 120)
    lines = [f"   Evidence: “{_cut(evidence.get('text'), snippet_chars)}”"]
    url = evidence.get("url")
    source = f"{title} — {url}" if isinstance(url, str) and url.startswith(("https://", "http://")) else title
    lines.append(f"   Source: {source}")
    if evidence.get("source") == "wikipedia":
        lines.append(f"   Excerpt from Wikipedia, CC BY-SA 4.0 ({LICENCE_URL})")
    elif evidence.get("source") == "demo":
        lines.append("   Demo passage written for VeriFact")
    return lines


def result_text(body: dict, max_claims: int, snippet_chars: int) -> str:
    """The reply for a finished check: the verdict, then each claim with its best passage."""
    icon, english, hindi = VERDICTS.get(body.get("verdict"), ("❔", str(body.get("verdict") or "Unknown result"), ""))
    head = [f"{icon} {english}"] + ([f"({hindi})"] if hindi else [])
    if body.get("note"):
        head.append(_cut(body["note"], 300))
    claims = body.get("claims") or []
    if not claims:
        head += ["", "I couldn't find a checkable claim (a statement of fact) in this message."]
    blocks = []
    for number, claim in enumerate(claims[:max_claims], 1):
        block = ["", f"{number}. {_cut(claim.get('claim'), CLAIM_CHARS)}",
                 f"   → {CLAIM_LABELS.get(claim.get('label'), str(claim.get('label')))}"]
        evidence = claim.get("evidence") or []
        best = next((e for e in evidence if e.get("passage_id") == claim.get("best_evidence_id")), None)
        best = best or (evidence[0] if evidence else None)
        block += _evidence_lines(best, snippet_chars) if best else ["   No relevant evidence found."]
        blocks.append(block)
    tail = []
    if len(claims) > max_claims:
        tail.append(f"\n…and {len(claims) - max_claims} more claims: see the web page for all of them ({PAGE_URL}).")
    tail += ["", DISCLAIMER]
    if body.get("check_id"):
        tail += ["", RATE_CONSENT]
    return fit("\n".join(head), ["\n".join(b) for b in blocks], "\n".join(tail))


def fit(head: str, blocks: list[str], tail: str, limit: int = TELEGRAM_MAX) -> str:
    """Join the parts, dropping claim blocks from the end (and saying so) until it fits Telegram's limit."""
    kept = list(blocks)
    while True:
        dropped = len(blocks) - len(kept)
        note = [f"\n(The reply was too long: {dropped} more claims are on the web page.)"] if dropped else []
        text = "\n".join([head, *kept, *note, tail])
        if utf16_len(text) <= limit or not kept:
            break
        kept.pop()
    while utf16_len(text) > limit:           # only a huge head or tail could get here; cut hard
        text = text[: len(text) - (utf16_len(text) - limit) - 1] + "…"
    return text
