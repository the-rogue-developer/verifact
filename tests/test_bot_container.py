"""The built bot image, run the way production runs it (read-only, no capabilities, 128 MB, secrets as
files), against stand-ins for Telegram and the API (tests/docker/bot_stub.py) on a private network.

Checks the whole path (/start, a text check, a captioned photo), that the logs hold no secret, text or
Telegram ID, that the container gets healthy, that SIGTERM stops it cleanly, that a Telegram outage keeps
it running and healthy (it must never fail a deploy), and its memory use. Needs the image, so it runs only
when VERIFACT_BOT_IMAGE names one (CI's image job sets it):

    docker build -f Dockerfile.bot -t verifact-bot:local .
    VERIFACT_BOT_IMAGE=verifact-bot:local python -m pytest -q tests/test_bot_container.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("VERIFACT_BOT_IMAGE", "")
TOKEN = "123456:TEST-token-for-container-tests-only-x"     # fake, shaped like a BotFather token
KEY = "test-bot-key-for-the-container-test-0001"
CLAIM = "Ranchi is the capital of Jharkhand."

pytestmark = pytest.mark.skipif(not IMAGE or shutil.which("docker") is None,
                                reason="bot image test: set VERIFACT_BOT_IMAGE (needs Docker)")


def docker(*args: str, check: bool = True) -> str:
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True).stdout.strip()


def production_flags(secrets: Path, name: str, network: str, settings: str) -> list[str]:
    """The bot's container settings from deploy/docker-compose.yml, as `docker run` flags. This does not
    test compose itself (how it creates the container and delivers secrets): tests/test_deploy_compose.py
    does, after the 2026-12-07 incident that this test could not see."""
    return ["--name", name, "--network", network, "--user", "10001:10001", "--read-only", "--tmpfs", "/tmp:size=1m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "128m",
            "-v", f"{secrets / 'telegram_bot_token'}:/run/secrets/telegram_bot_token:ro",
            "-v", f"{secrets / 'bot_api_key'}:/run/secrets/bot_api_key:ro",
            "-e", f"VERIFACT_BOT_SET={settings}", IMAGE]


def health(name: str) -> str:
    return docker("inspect", "--format", "{{.State.Health.Status}}", name, check=False)


def wait_for(condition, timeout: float = 30, step: float = 0.5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(step)
    return condition()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    run_id = uuid.uuid4().hex[:8]
    network, stub = f"vf-bot-{run_id}", f"vf-bot-stub-{run_id}"
    secrets = tmp_path_factory.mktemp("secrets")
    (secrets / "telegram_bot_token").write_text(TOKEN + "\n", encoding="utf-8")
    (secrets / "bot_api_key").write_text(KEY + "\n", encoding="utf-8")
    for file in secrets.iterdir():
        file.chmod(0o644)     # readable by uid 10001; the server's files are owned by it with mode 400 (no chown here)
    names = []
    docker("network", "create", network)
    try:
        docker("run", "-d", "--rm", "--name", stub, "--network", network, "--network-alias", "stub",
               "-e", f"STUB_TOKEN={TOKEN}", "-e", f"STUB_KEY={KEY}",
               "-v", f"{ROOT / 'tests' / 'docker'}:/stub:ro", IMAGE, "python", "/stub/bot_stub.py")
        assert wait_for(lambda: "stub ready" in docker("logs", stub, check=False), 20)
        yield {"network": network, "stub": stub, "secrets": secrets, "run_id": run_id, "names": names}
    finally:
        for name in names + [stub]:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        subprocess.run(["docker", "network", "rm", network], capture_output=True)


def stub_state(env) -> dict:
    out = docker("exec", env["stub"], "python", "-c",
                 "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8081/_log').read().decode())")
    return json.loads(out)


def test_the_bot_answers_end_to_end_under_production_restrictions(env):
    name = f"vf-bot-{env['run_id']}-main"
    env["names"].append(name)
    docker("run", "-d", *production_flags(env["secrets"], name, env["network"],
                                          "bot.api_url=http://stub:8000;bot.telegram_url=http://stub:8081;"
                                          "bot.poll_timeout_s=2"))
    assert wait_for(lambda: any(c["method"] == "editMessageText" for c in stub_state(env)["calls"])), \
        docker("logs", name, check=False)
    state = stub_state(env)
    sent = [c["body"]["text"] for c in state["calls"] if c["method"] == "sendMessage"]
    edits = [c["body"]["text"] for c in state["calls"] if c["method"] == "editMessageText"]
    assert "Telegram's servers" in sent[0]                                   # /start
    assert any("send the text as a normal message" in t for t in sent)       # the captioned photo
    assert "Supported by the evidence found" in edits[0] and "CC BY-SA 4.0" in edits[0]
    assert state["api_calls"] == 1 and state["api_key_ok"] and state["bad_token"] == 0
    assert wait_for(lambda: health(name) == "healthy", 30), health(name)

    usage = docker("stats", "--no-stream", "--format", "{{.MemUsage}}", name)    # e.g. "25.6MiB / 128MiB"
    print(f"\nbot memory after the checks: {usage}")                          # recorded in RESULTS.md
    used = usage.split("/")[0].strip()
    assert used.endswith(("KiB", "MiB")) and (used.endswith("KiB") or float(used[:-3]) < 100)

    started = time.monotonic()
    docker("stop", "-t", "15", name)
    assert time.monotonic() - started < 10                                   # SIGTERM is handled, not killed
    assert docker("inspect", "--format", "{{.State.ExitCode}}", name) == "0"
    logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True)
    output = logs.stdout + logs.stderr
    events = [json.loads(line)["event"] for line in logs.stdout.splitlines() if line.startswith("{")]
    assert {"bot_started", "command", "check_done", "not_text", "bot_stopped"} <= set(events)
    for secret in (TOKEN, KEY, CLAIM, "Jharkhand", "987654321"):
        assert secret not in output


def test_telegram_unreachable_keeps_the_bot_running_and_healthy(env):
    name = f"vf-bot-{env['run_id']}-offline"
    env["names"].append(name)
    docker("run", "-d", *production_flags(env["secrets"], name, env["network"],
                                          "bot.api_url=http://stub:8000;bot.telegram_url=http://no-such-host.invalid;"
                                          "bot.backoff_initial_s=1;bot.backoff_max_s=2"))
    assert wait_for(lambda: health(name) == "healthy", 30), health(name)
    time.sleep(6)
    assert docker("inspect", "--format", "{{.State.Status}} {{.RestartCount}}", name) == "running 0"
    assert health(name) == "healthy"
    events = [json.loads(line)["event"] for line in docker("logs", name).splitlines() if line.startswith("{")]
    assert events.count("telegram_unreachable") >= 3 and "bot_started" not in events


def test_a_rejected_token_exits_2(env, tmp_path):
    wrong = tmp_path / "telegram_bot_token"
    wrong.write_text("654321:TEST-a-token-the-stub-does-not-accept\n", encoding="utf-8")
    wrong.chmod(0o644)
    (tmp_path / "bot_api_key").write_text(KEY, encoding="utf-8")
    (tmp_path / "bot_api_key").chmod(0o644)
    name = f"vf-bot-{env['run_id']}-badtoken"
    env["names"].append(name)
    docker("run", *production_flags(tmp_path, name, env["network"],
                                    "bot.api_url=http://stub:8000;bot.telegram_url=http://stub:8081"), check=False)
    assert docker("inspect", "--format", "{{.State.ExitCode}}", name) == "2"
    output = docker("logs", name)
    assert '"event": "token_rejected"' in output and "654321" not in output
