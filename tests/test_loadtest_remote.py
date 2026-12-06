"""scripts/run_loadtest.py --url: uncached slices never repeat a message; server-time percentiles."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_loadtest  # noqa: E402


def test_slices_are_disjoint_cover_everything_and_keep_order():
    messages = [f"m{i}" for i in range(66)]
    slices = run_loadtest.message_slices(messages, 3)
    assert [len(s) for s in slices] == [22, 22, 22]
    assert sum(slices, []) == messages
    uneven = run_loadtest.message_slices(messages[:7], 3)
    assert [len(s) for s in uneven] == [3, 2, 2] and sum(uneven, []) == messages[:7]
    assert run_loadtest.message_slices(messages, 0) == []      # --cached-only: no uncached runs


def test_server_percentiles_use_nearest_rank_and_skip_missing():
    values = [float(v) for v in range(1, 101)] + [None]
    result = run_loadtest.percentiles(values)
    assert (result["server_p50_ms"], result["server_p95_ms"], result["server_max_ms"]) == (50.0, 95.0, 100.0)
    assert run_loadtest.percentiles([])["server_p50_ms"] is None


def test_warm_cache_sends_each_message_once_and_retries_when_busy(monkeypatch):
    import io
    import urllib.error

    monkeypatch.setattr(run_loadtest.time, "sleep", lambda _s: None)
    cached = {"a"}
    busy = {"b": 1, "c": 5}            # b: one 503 then fine; c: always 429
    calls = []

    def send(text):
        calls.append(text)
        if busy.get(text, 0) > 0:
            busy[text] -= 1
            code = 503 if text == "b" else 429
            raise urllib.error.HTTPError("u", code, "busy", {}, io.BytesIO())
        was = text in cached
        cached.add(text)
        return {"cached": was}

    counts = run_loadtest.warm_cache(["a", "b", "c", "d"], send, attempts=3)
    assert counts == {"sent": 3, "hits": 1, "misses": 2, "errors": 1}
    assert calls == ["a", "b", "b", "c", "c", "c", "d"]      # one at a time, in order, bounded retries


def test_remote_mode_needs_the_key_in_the_environment(monkeypatch):
    import pytest

    monkeypatch.delenv("VERIFACT_LOADTEST_KEY", raising=False)
    with pytest.raises(SystemExit, match="VERIFACT_LOADTEST_KEY"):
        run_loadtest.main(["--url", "https://example.invalid", "--label", "x"])
