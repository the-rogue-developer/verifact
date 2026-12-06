"""VeriFact Telegram bot (Phase 3, M5): python -m verifact.bot.

Long polling (no webhook, so no public route), one API call at a time through the private network,
a per-Telegram-user rate limit, and logs that never hold message text, raw Telegram IDs or the token.
Imports only the standard library, httpx and PyYAML, so its image needs no torch or FastAPI.
"""
