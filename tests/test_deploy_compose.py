"""deploy.sh with the REAL deploy/docker-compose.yml and real Docker: compose-level errors fail here.

Why this exists (docs/operations.md, incident 2026-12-07): the first real `reload` with the bot enabled
failed inside docker compose ("cannot create secret ... in read-only service bot: `file` is the sole
supported option") and took the API down with it. No test caught it, because none ran compose itself:
test_deploy.py runs deploy.sh against a fake `docker`, and test_bot_container.py starts the bot image
with `docker run`, mounting the secrets the way compose was *assumed* to. This test runs deploy.sh
unchanged, so compose creates every container exactly as on the server.

What is real: deploy.sh, the compose file, the Caddyfile, the pinned Caddy and Redis images, the bot
image (VERIFACT_BOT_IMAGE), read_only, the secret files (owned by uid 10001, mode 400), the network.
What is a stand-in: the API image (the bot image running tests/docker/bot_stub.py behind a `uvicorn`
shim, so the compose file's `command:` works unchanged), Telegram (the same stub, port 8081), and the
git remote (a local bare repo with two commits). Images are tagged with those commits' tags, so
deploy.sh finds them on the host and never pulls our images.

It runs only on Linux with Docker, git, flock and root or passwordless sudo (to give the secret files
to uid 10001), and only when VERIFACT_BOT_IMAGE names a built bot image. CI's image job runs it:

    docker build -f Dockerfile.bot -t verifact-bot:local .
    VERIFACT_BOT_IMAGE=verifact-bot:local python -m pytest -q tests/test_deploy_compose.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOT_IMAGE = os.environ.get("VERIFACT_BOT_IMAGE", "")
REGISTRY = "ghcr.io/the-rogue-developer"
TOKEN = "123456:TEST-token-for-the-compose-test-only-x"     # fake, shaped like a BotFather token
KEY = "test-bot-key-for-the-compose-test-00001"
BOT_UID = 10001


def usable() -> str | None:
    if not BOT_IMAGE:
        return "set VERIFACT_BOT_IMAGE to a built bot image"
    if os.name == "nt":
        return "Linux only"
    for tool in ("docker", "git", "flock", "bash"):
        if shutil.which(tool) is None:
            return f"needs {tool}"
    if os.geteuid() != 0 and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        return "needs root or passwordless sudo (the secret files belong to uid 10001)"
    return None


pytestmark = pytest.mark.skipif(usable() is not None, reason=f"real compose test: {usable()}")


def sh(*args: str, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=check, capture_output=True, text=True, **kwargs)


def as_root(*args: str) -> None:
    sh(*(args if os.geteuid() == 0 else ("sudo", "-n", *args)))


STUB_API_DOCKERFILE = f"""\
FROM {BOT_IMAGE}
USER root
COPY bot_stub.py /stub/bot_stub.py
RUN printf '#!/bin/sh\\nexec python /stub/bot_stub.py\\n' > /usr/local/bin/uvicorn && chmod 755 /usr/local/bin/uvicorn
ENV STUB_TOKEN={TOKEN} STUB_KEY={KEY}
USER 10001
HEALTHCHECK --interval=2s --timeout=2s --start-period=10s --start-interval=1s --retries=3 \\
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=1)"]
"""
BROKEN_BOT_DOCKERFILE = f'FROM {BOT_IMAGE}\nCMD ["python", "-c", "raise SystemExit(1)"]\n'


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    work = tmp_path_factory.mktemp("compose")
    project = f"vf-e2e-{uuid.uuid4().hex[:8]}"

    # Two commits of the deploy files, served by a local "origin".
    source = work / "source"
    for folder in ("deploy", "web"):
        shutil.copytree(ROOT / folder, source / folder)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    sh("git", "init", "-q", str(source))
    sh(*git, "-C", str(source), "add", "-A")
    sh(*git, "-C", str(source), "commit", "-q", "-m", "A")
    commit_a = sh("git", "-C", str(source), "rev-parse", "HEAD").stdout.strip()
    (source / "deploy" / "release-b").write_text("B\n", encoding="utf-8")
    sh(*git, "-C", str(source), "add", "-A")
    sh(*git, "-C", str(source), "commit", "-q", "-m", "B")
    commit_b = sh("git", "-C", str(source), "rev-parse", "HEAD").stdout.strip()
    sh("git", "clone", "-q", "--bare", str(source), str(work / "origin.git"))
    home = work / "home"
    home.mkdir()
    sh("git", "clone", "-q", str(work / "origin.git"), str(home / "repo"))
    sh("git", "-C", str(home / "repo"), "checkout", "-q", "--detach", commit_a)

    # Images under the names and tags the compose file asks for.
    tags = {commit: f"sha-{commit[:12]}" for commit in (commit_a, commit_b)}
    build = work / "build"
    build.mkdir()
    shutil.copy(ROOT / "tests" / "docker" / "bot_stub.py", build / "bot_stub.py")
    (build / "Dockerfile.api").write_text(STUB_API_DOCKERFILE, encoding="utf-8")
    (build / "Dockerfile.broken").write_text(BROKEN_BOT_DOCKERFILE, encoding="utf-8")
    images = []

    def make_images(commit: str, broken_bot: bool) -> None:
        """A commit's two images. deploy.sh prunes all but the current and previous commit's, so a test
        that deploys a commit makes its images right before."""
        tag = tags[commit]
        images.extend([f"{REGISTRY}/verifact-api:{tag}", f"{REGISTRY}/verifact-bot:{tag}"])
        sh("docker", "build", "-q", "-f", str(build / "Dockerfile.api"), "-t", images[-2], str(build))
        if broken_bot:                                                    # a bot that crashes at start
            sh("docker", "build", "-q", "-f", str(build / "Dockerfile.broken"), "-t", images[-1], str(build))
        else:                                                             # the real bot
            sh("docker", "tag", BOT_IMAGE, images[-1])

    make_images(commit_a, broken_bot=False)

    # The server's .env and the bot's secret files, as docs/deploy.md step 11 sets them up.
    env_lines = ["VERIFACT_DOMAIN=http://localhost", "HF_TOKEN=not-used-by-the-stub", "COMPOSE_PROFILES=bot",
                 "VERIFACT_BOT_SET_EXTRA=bot.telegram_url=http://api:8081;bot.poll_timeout_s=2"]
    (home / ".env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    secrets = home / "secrets"
    secrets.mkdir(mode=0o700)
    for name, value in (("telegram_bot_token", TOKEN), ("bot_api_key", KEY)):
        (secrets / name).write_text(value + "\n", encoding="utf-8")
        as_root("chown", f"{BOT_UID}:{BOT_UID}", str(secrets / name))
        as_root("chmod", "400", str(secrets / name))

    def deploy(*command: str) -> subprocess.CompletedProcess:
        # Not VERIFACT_BOT_IMAGE: deploy.sh reads that name as the bot's repository (default: ghcr.io/...).
        env = {key: value for key, value in os.environ.items() if key not in ("VERIFACT_BOT_IMAGE", "VERIFACT_IMAGE")}
        env.update(VERIFACT_HOME=str(home), VERIFACT_PROJECT=project, HEALTH_TIMEOUT="180",
                   BOT_HEALTH_TIMEOUT="60", HEALTH_INTERVAL="2")
        return subprocess.run(["bash", str(ROOT / "deploy" / "deploy.sh"), *command], env=env,
                              capture_output=True, text=True)

    def container(service: str) -> str:
        return sh("docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={project}",
                  "--filter", f"label=com.docker.compose.service={service}").stdout.strip()

    def stub_calls() -> list[str]:
        out = sh("docker", "exec", container("api"), "python", "-c",
                 "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8081/_log').read().decode())")
        return [call["method"] for call in json.loads(out.stdout)["calls"]]

    site = {"deploy": deploy, "container": container, "stub_calls": stub_calls, "home": home,
            "a": commit_a, "b": commit_b, "make_images": make_images}
    try:
        yield site
    finally:
        compose = ["docker", "compose", "-p", project, "-f", str(home / "repo" / "deploy" / "docker-compose.yml"),
                   "--env-file", str(home / ".env")]
        subprocess.run([*compose, "--profile", "bot", "down", "-v", "-t", "0"], capture_output=True,
                       env={**os.environ, "IMAGE_TAG": "x", "VERIFACT_SECRETS_DIR": str(secrets)})
        subprocess.run(["docker", "image", "rm", "-f", *sorted(set(images))], capture_output=True)
        as_root("rm", "-rf", str(secrets))


def health(container_id: str) -> str:
    return sh("docker", "inspect", "--format", "{{.State.Health.Status}}", container_id).stdout.strip()


def test_1_deploy_starts_the_real_compose_bot_with_its_read_only_secrets(site):
    result = site["deploy"]("deploy", site["a"])
    assert result.returncode == 0, result.stderr
    err = result.stderr
    assert err.index("api healthy") < err.index("starting bot") < err.index("bot healthy")
    status = site["deploy"]("status").stdout
    assert "api:      healthy" in status and "bot:      healthy" in status
    # The bot read its token and key from the read-only secret files and is polling.
    assert {"getMe", "getUpdates"} <= set(site["stub_calls"]())


def test_2_reload_with_a_broken_bot_config_keeps_the_api_and_stops_the_bot(site):
    api_before = site["container"]("api")
    env = site["home"] / ".env"
    good = env.read_text(encoding="utf-8")
    env.write_text(good.replace("bot.poll_timeout_s=2", "bot.poll_timeout_s=2;bot.queue_size=0"),
                   encoding="utf-8")                                    # a config mistake: the bot exits 2
    try:
        result = site["deploy"]("reload")
    finally:
        env.write_text(good, encoding="utf-8")
    assert result.returncode == 1
    assert "The API is up and the bot is stopped" in result.stderr
    assert site["container"]("api") == api_before and health(api_before) == "healthy"   # untouched
    assert site["container"]("bot") == ""
    result = site["deploy"]("reload")                       # fixed: the bot comes back
    assert result.returncode == 0, result.stderr
    assert health(site["container"]("bot")) == "healthy"


def test_3_a_release_whose_bot_crashes_is_rolled_back(site):
    site["make_images"](site["b"], broken_bot=True)
    result = site["deploy"]("deploy", site["b"])
    assert result.returncode == 1
    assert "its bot failed" in result.stderr and f"rolled back to {site['a']}" in result.stderr
    state = (site["home"] / "state" / "current").read_text(encoding="utf-8").strip()
    assert state == site["a"]
    status = site["deploy"]("status").stdout
    assert "api:      healthy" in status and "bot:      healthy" in status


def test_4_a_missing_secret_file_changes_nothing(site):
    token = site["home"] / "secrets" / "telegram_bot_token"
    as_root("mv", str(token), str(token) + ".away")
    try:
        api_before, bot_before = site["container"]("api"), site["container"]("bot")
        result = site["deploy"]("deploy", site["b"])
        assert result.returncode == 1 and "telegram_bot_token is missing" in result.stderr
        assert "nothing was changed" in result.stderr
        assert (site["container"]("api"), site["container"]("bot")) == (api_before, bot_before)
    finally:
        as_root("mv", str(token) + ".away", str(token))
