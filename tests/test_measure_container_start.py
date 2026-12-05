"""scripts/measure_container_start.py: compose must use the read-only token from .env, not a shell token."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import measure_container_start as mcs  # noqa: E402


def test_a_shell_token_is_dropped_when_env_file_sets_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "shell-write-token")
    (tmp_path / ".env").write_text("REDIS_URL=redis://x\nHF_TOKEN=read-only-token\n", encoding="utf-8")
    assert "HF_TOKEN" not in mcs.compose_env()


def test_a_shell_token_is_kept_when_env_file_has_none(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "shell-token")
    (tmp_path / ".env").write_text("HF_TOKEN=\n", encoding="utf-8")
    assert mcs.compose_env()["HF_TOKEN"] == "shell-token"
    (tmp_path / ".env").unlink()
    assert mcs.compose_env()["HF_TOKEN"] == "shell-token"
