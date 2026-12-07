"""deploy.sh with the REAL deploy/docker-compose.yml and real Docker: compose-level errors fail here.

Why this exists (docs/operations.md, incident 2026-12-07): the first real `reload` with the bot enabled
failed inside docker compose ("cannot create secret ... in read-only service bot: `file` is the sole
supported option") and took the API down with it. No test caught it, because none ran compose itself:
test_deploy.py runs deploy.sh against a fake `docker`, and test_bot_container.py starts the bot image
with `docker run`, mounting the secrets the way compose was *assumed* to. This test runs deploy.sh
unchanged, so compose creates every container exactly as on the server.

What is real: deploy.sh, the compose file, the Caddyfile, the pinned Caddy, Redis and Postgres images,
the bot image (VERIFACT_BOT_IMAGE), the API image (VERIFACT_API_IMAGE) with its real create_app, check-log
writer and config, read_only, the secret files (owned by uid 10001 or 70, as on the server), the networks,
the migrations and pg_hba.conf (M4).
What is a stand-in: the API's models (tests/docker/api_stub.py: a fake model loader behind a `uvicorn`
shim, so the compose file's `command:` works unchanged), Telegram (bot_stub.py on the API's port 8081),
and the git remote (a local bare repo with two commits; B adds a migration). Images are tagged with those
commits' tags, so deploy.sh finds them on the host and never pulls our images.

It runs only on Linux with Docker, git, flock and root or passwordless sudo (to give the secret files
to uid 10001 and 70), and only when VERIFACT_BOT_IMAGE and VERIFACT_API_IMAGE name built images. CI's
image job runs it:

    docker build -t verifact-api:local . && docker build -f Dockerfile.bot -t verifact-bot:local .
    VERIFACT_API_IMAGE=verifact-api:local VERIFACT_BOT_IMAGE=verifact-bot:local \
        python -m pytest -q tests/test_deploy_compose.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOT_IMAGE = os.environ.get("VERIFACT_BOT_IMAGE", "")
API_IMAGE = os.environ.get("VERIFACT_API_IMAGE", "")
REGISTRY = "ghcr.io/the-rogue-developer"
TOKEN = "123456:TEST-token-for-the-compose-test-only-x"     # fake, shaped like a BotFather token
KEY = "test-bot-key-for-the-compose-test-00001"
BOT_UID = API_UID = 10001
PG_UID = 70
WEB_TEXT = "Kalindi Varmaputra said the Ranchi metro opens in 2031."     # must never reach the database
MIGRATIONS = len(sorted((ROOT / "deploy" / "migrations").glob("[0-9][0-9][0-9][0-9]_*.sql")))


def usable() -> str | None:
    if not BOT_IMAGE or not API_IMAGE:
        return "set VERIFACT_BOT_IMAGE and VERIFACT_API_IMAGE to built images"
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


# The real API image; only `uvicorn` (the compose command) is replaced by the stub that runs the real app
# with a fake model loader. A faster health check than the image's, for the test only.
STUB_API_DOCKERFILE = f"""\
FROM {API_IMAGE}
USER root
COPY bot_stub.py api_stub.py /stub/
RUN printf '#!/bin/sh\\nexec python /stub/api_stub.py\\n' > /opt/venv/bin/uvicorn && chmod 755 /opt/venv/bin/uvicorn
ENV STUB_TOKEN={TOKEN} STUB_KEY={KEY}
USER 10001
HEALTHCHECK --interval=2s --timeout=2s --start-period=60s --start-interval=1s --retries=3 \\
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
    # B adds an additive migration: rolling back from B to A must leave A's API writing into B's schema.
    migration = source / "deploy" / "migrations" / f"{MIGRATIONS + 1:04d}_test_note.sql"
    migration.write_text("ALTER TABLE checks ADD COLUMN test_note text;\n", encoding="utf-8")
    with open(source / "deploy" / "migrations" / "CHECKSUMS", "a", encoding="utf-8") as checksums:
        checksums.write(f"{hashlib.sha256(migration.read_bytes()).hexdigest()}  {migration.name}\n")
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
    for stub in ("bot_stub.py", "api_stub.py"):
        shutil.copy(ROOT / "tests" / "docker" / stub, build / stub)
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
    # ... and the database's (step 12): the key named `bot`, so the check log records the bot's channel; a
    # short writer back-off so the stopped-database test doesn't wait 30 s; and room for the test's own
    # anonymous requests, which all come from one address.
    env_lines = ["VERIFACT_DOMAIN=http://localhost", "HF_TOKEN=not-used-by-the-stub", "COMPOSE_PROFILES=bot,db",
                 f"VERIFACT_API_KEY_HASHES=bot={hashlib.sha256(KEY.encode()).hexdigest()}",
                 "VERIFACT_SET_EXTRA=store.backoff_s=2;store.idle_ping_s=2;api.rate_limits.anonymous=[300/minute, 3000/day]",
                 "VERIFACT_BOT_SET_EXTRA=bot.telegram_url=http://api:8081;bot.poll_timeout_s=2"]
    (home / ".env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    secrets = home / "secrets"
    secrets.mkdir(mode=0o700)
    (secrets / "api").mkdir(mode=0o711)
    (secrets / "api").chmod(0o711)
    files = [("telegram_bot_token", TOKEN, f"{BOT_UID}:{BOT_UID}", "400"),
             ("bot_api_key", KEY, f"{BOT_UID}:{BOT_UID}", "400"),
             ("postgres_password", "owner-password-for-the-test", f"{PG_UID}:{PG_UID}", "400"),
             ("api/db_password", "app-password-for-the-test", f"{PG_UID}:{API_UID}", "440"),
             ("api/checklog_hmac_key", "hmac-key-for-the-test", f"{API_UID}:{API_UID}", "400")]
    for name, value, owner, mode in files:
        (secrets / name).write_text(value + "\n", encoding="utf-8")
        as_root("chown", owner, str(secrets / name))
        as_root("chmod", mode, str(secrets / name))

    def deploy(*command: str, **extra_env: str) -> subprocess.CompletedProcess:
        # Not VERIFACT_BOT_IMAGE: deploy.sh reads that name as the bot's repository (default: ghcr.io/...).
        env = {key: value for key, value in os.environ.items() if key not in ("VERIFACT_BOT_IMAGE", "VERIFACT_IMAGE")}
        env.update(VERIFACT_HOME=str(home), VERIFACT_PROJECT=project, HEALTH_TIMEOUT="180",
                   BOT_HEALTH_TIMEOUT="60", HEALTH_INTERVAL="2", **extra_env)
        return subprocess.run(["bash", str(ROOT / "deploy" / "deploy.sh"), *command], env=env,
                              capture_output=True, text=True)

    def container(service: str) -> str:
        return sh("docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={project}",
                  "--filter", f"label=com.docker.compose.service={service}").stdout.strip()

    def stub_calls() -> list[str]:
        out = sh("docker", "exec", container("api"), "python", "-c",
                 "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8081/_log').read().decode())")
        return [call["method"] for call in json.loads(out.stdout)["calls"]]

    def psql(sql: str) -> str:
        """As the owner, on the container's socket (as deploy.sh does)."""
        return sh("docker", "exec", container("postgres"), "psql", "-X", "-At", "-U", "verifact", "-d", "verifact",
                  "-c", sql).stdout.strip()

    def api_request(path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict, float]:
        """An HTTP request from inside the API container: (status, JSON body, seconds)."""
        code = ("import json, sys, time, urllib.request, urllib.error\n"
                "path, body, headers = json.loads(sys.argv[1])\n"
                "data = None if body is None else json.dumps(body).encode()\n"
                "request = urllib.request.Request('http://127.0.0.1:8000' + path, data=data, "
                "headers={'Content-Type': 'application/json', **headers})\n"
                "began = time.monotonic()\n"
                "try:\n    response = urllib.request.urlopen(request, timeout=20); status = response.status\n"
                "except urllib.error.HTTPError as error:\n    response, status = error, error.code\n"
                "print(json.dumps([status, json.loads(response.read() or b'{}'), time.monotonic() - began]))\n")
        out = sh("docker", "exec", container("api"), "python", "-c", code, json.dumps([path, body, headers or {}]))
        status, payload, seconds = json.loads(out.stdout)
        return status, payload, seconds

    site = {"deploy": deploy, "container": container, "stub_calls": stub_calls, "home": home,
            "a": commit_a, "b": commit_b, "make_images": make_images, "psql": psql, "api": api_request}
    try:
        yield site
    finally:
        compose = ["docker", "compose", "-p", project, "-f", str(home / "repo" / "deploy" / "docker-compose.yml"),
                   "--env-file", str(home / ".env")]
        subprocess.run([*compose, "--profile", "bot", "--profile", "db", "down", "-v", "-t", "0"], capture_output=True,
                       env={**os.environ, "IMAGE_TAG": "x", "VERIFACT_SECRETS_DIR": str(secrets)})
        subprocess.run(["docker", "image", "rm", "-f", *sorted(set(images))], capture_output=True)
        as_root("rm", "-rf", str(secrets))


def health(container_id: str) -> str:
    return sh("docker", "inspect", "--format", "{{.State.Health.Status}}", container_id).stdout.strip()


def wait_for(condition, timeout: float = 60.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(1)
    return False


def test_1_deploy_starts_the_real_compose_bot_with_its_read_only_secrets(site):
    result = site["deploy"]("deploy", site["a"])
    assert result.returncode == 0, result.stderr
    err = result.stderr
    assert err.index("api healthy") < err.index("starting bot") < err.index("bot healthy")
    status = site["deploy"]("status").stdout
    assert "api:      healthy" in status and "bot:      healthy" in status
    # The bot read its token and key from the read-only secret files and is polling.
    assert {"getMe", "getUpdates"} <= set(site["stub_calls"]())
    # M4: postgres was started first and on its own, migrated, and the API logs checks into it.
    assert err.index("applying migration 0001_check_log.sql") < err.index("starting redis api caddy")
    assert "db:       healthy" in status and "warning: database" not in err
    assert site["psql"]("SELECT string_agg(version::text, ',' ORDER BY version) FROM schema_migrations") == \
        ",".join(str(n) for n in range(1, MIGRATIONS + 1))


def test_1b_every_check_is_logged_without_its_text_and_the_app_role_cannot_read(site):
    psql = site["psql"]
    status, body, _ = site["api"]("/verify", {"text": WEB_TEXT}, {"X-VeriFact-Client": "web"})
    assert status == 200, body
    assert site["api"]("/verify", {"text": "🙂🙂"})[0] == 422
    assert wait_for(lambda: psql(f"SELECT count(*) FROM checks WHERE request_id = '{body['request_id']}'") == "1")
    row = psql(f"SELECT channel, status, verdict, n_claims, length(message_hmac), git_sha IS NOT NULL "
               f"FROM checks WHERE request_id = '{body['request_id']}'")
    assert row == "web|200|TRUE|1|32|t"
    assert psql(f"SELECT label, best_evidence_id, evidence_ids FROM check_claims "
                f"WHERE request_id = '{body['request_id']}'") == "SUPPORTS|p1|{p1}"
    assert wait_for(lambda: psql("SELECT count(*) FROM checks WHERE channel = 'bot'") != "0")   # the bot's check
    assert wait_for(lambda: psql("SELECT count(*) FROM checks WHERE status = 422 AND channel = 'api'") == "1")
    # No message or claim text anywhere in the database: a full dump, searched.
    dump = sh("docker", "exec", site["container"]("postgres"), "pg_dump", "-U", "verifact", "-d", "verifact").stdout
    assert WEB_TEXT not in dump and "Varmaputra" not in dump and "Ranchi is the capital" not in dump
    # The API's role can insert, and nothing else: no reading back, no changing, no deleting.
    code = ("import psycopg, sys\n"
            "pw = open('/run/verifact-secrets/db_password').read().strip()\n"
            "c = psycopg.connect(host='postgres', dbname='verifact', user='verifact_app', password=pw, autocommit=True)\n"
            "for sql in ('SELECT count(*) FROM checks', 'UPDATE checks SET status = 1', 'DELETE FROM check_claims',"
            " 'SELECT * FROM schema_migrations', 'CREATE TABLE x (a int)'):\n"
            "    try:\n        c.execute(sql); print('ALLOWED', sql)\n"
            "    except psycopg.errors.InsufficientPrivilege:\n        print('denied')\n")
    out = sh("docker", "exec", site["container"]("api"), "python", "-c", code).stdout.split()
    assert out == ["denied"] * 5
    health = site["api"]("/health")[1]
    assert health["database"] == "ok" and health["database_dropped"] == 0


APP_ROLE_PROBE = """\
import psycopg, sys
pw = open('/run/verifact-secrets/db_password').read().strip()
c = psycopg.connect(host='postgres', dbname='verifact', user='verifact_app', password=pw, autocommit=True)
for sql in sys.argv[1:]:
    try:
        c.execute(sql); print('allowed')
    except psycopg.errors.InsufficientPrivilege:
        print('denied')
"""


def test_1c_a_vote_is_stored_scrubbed_exported_reviewed_and_its_text_expires(site):
    """M4, PR B, on the real database with the real deploy.sh: the scrubbed vote, one vote per check,
    the app role's narrow grants, the export, the review and the 180-day text retention."""
    psql = site["psql"]
    text = "Call 9876543210 or mail kalindi@example.com: the Ranchi metro opens in 2031."
    status, check, _ = site["api"]("/verify", {"text": text}, {"X-VeriFact-Client": "web"})
    assert status == 200 and len(check["check_id"]) == 22
    vote = {"check_id": check["check_id"], "rating": "down", "reason": "outdated",
            "comment": "Wrong, ring me on +91 98765 43210"}
    status, saved, _ = site["api"]("/feedback", vote)
    assert status == 200 and saved["saved"] is True, saved
    where = f"WHERE check_id = '{check['check_id']}'"
    assert psql(f"SELECT channel, rating, reason, comment, claims_scrubbed FROM feedback {where}") == \
        'web|down|outdated|Wrong, ring me on [PHONE]|{"email": 1, "phone": 1}'
    assert psql(f"SELECT claim, label, evidence_ids FROM feedback_claims {where}") == \
        "Call [PHONE] or mail [EMAIL]: the Ranchi metro opens in 2031.|SUPPORTS|{p1}"
    assert psql(f"SELECT f.request_id = c.request_id FROM feedback f JOIN checks c USING (request_id) {where}") == "t"
    # One vote per check: a second one replaces the first.
    assert site["api"]("/feedback", {"check_id": check["check_id"], "rating": "up"})[0] == 200
    assert psql(f"SELECT count(*), max(rating), max(reason) IS NULL FROM feedback {where}") == "1|up|t"
    assert site["api"]("/feedback", {"check_id": "A" * 22, "rating": "up"})[0] == 404
    dump = sh("docker", "exec", site["container"]("postgres"), "pg_dump", "-U", "verifact", "-d", "verifact").stdout
    assert "9876543210" not in dump and "98765 43210" not in dump and "kalindi@example.com" not in dump

    # The API's role: the upsert's grants and nothing more (docs/plans/m4.md, change 1).
    probes = {"SELECT check_id FROM feedback": "allowed",            # the conflict target: needed by ON CONFLICT
              "SELECT rating FROM feedback": "denied", "SELECT comment FROM feedback": "denied",
              "SELECT * FROM feedback": "denied", "SELECT * FROM feedback_claims": "denied",
              "UPDATE feedback SET review_status = 'accepted'": "denied",
              "UPDATE feedback SET channel = 'api'": "denied", "UPDATE feedback_claims SET claim = 'x'": "denied",
              "DELETE FROM feedback": "denied", "DELETE FROM feedback_claims": "denied",
              "INSERT INTO feedback (check_id, request_id, channel, rating, review_status) VALUES "
              "('x', gen_random_uuid(), 'web', 'up', 'accepted')": "denied",
              "SELECT count(*) FROM checks": "denied"}
    out = sh("docker", "exec", site["container"]("api"), "python", "-c", APP_ROLE_PROBE, *probes).stdout.split()
    assert dict(zip(probes, out)) == probes

    # The export: settled votes as JSON lines, mode 600, marked exported; a second run finds nothing new.
    result = site["deploy"]("export-feedback", FEEDBACK_SETTLE="0 seconds")
    assert result.returncode == 0, result.stderr
    [export] = sorted((site["home"] / "exports").glob("feedback-*.jsonl"))
    assert oct(export.stat().st_mode & 0o777) == "0o600"
    lines = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines()]
    mine = next(line for line in lines if line["claims"][0]["claim"].startswith("Call [PHONE]"))
    # The later 👍 replaced the whole earlier vote, its reason and comment too.
    assert (mine["rating"], mine["channel"], mine["reason"], mine["comment"]) == ("up", "web", None, None)
    assert "check_id" not in mine and "request_id" not in mine and "9876543210" not in export.read_text("utf-8")
    assert psql(f"SELECT review_status FROM feedback {where}") == "exported"
    again = site["deploy"]("export-feedback", FEEDBACK_SETTLE="0 seconds")
    assert again.returncode == 0 and "no new feedback" in again.stderr

    # The review, by the ids in the export file; an id that wasn't exported is not touched.
    result = site["deploy"]("review", "accepted", f"{mine['id']},999999")
    assert result.returncode == 0 and "1 of 2 votes marked accepted" in result.stderr
    assert psql(f"SELECT review_status, reviewed_at IS NOT NULL FROM feedback {where}") == "accepted|t"
    assert site["deploy"]("review", "maybe", "1").returncode == 1

    # Retention: after FEEDBACK_TEXT_KEEP the claim and comment text go; the rating and labels stay.
    result = site["deploy"]("nightly", FEEDBACK_TEXT_KEEP="0 seconds")
    assert result.returncode == 0, result.stderr
    assert psql(f"SELECT rating, comment IS NULL, text_removed_at IS NOT NULL FROM feedback {where}") == "up|t|t"
    assert psql(f"SELECT claim IS NULL, label FROM feedback_claims {where}") == "t|SUPPORTS"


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


def test_5_after_a_rollback_across_a_migration_the_older_release_still_writes(site):
    # Test 3 deployed B (whose migration 0002 was applied before its bot failed) and rolled back to A.
    psql = site["psql"]
    assert psql("SELECT string_agg(version::text, ',' ORDER BY version) FROM schema_migrations") == \
        ",".join(str(n) for n in range(1, MIGRATIONS + 2))
    assert (site["home"] / "state" / "current").read_text(encoding="utf-8").strip() == site["a"]
    before = int(psql("SELECT count(*) FROM checks"))
    status, body, _ = site["api"]("/verify", {"text": "Ranchi is the capital of Jharkhand. (after rollback)"})
    assert status == 200
    assert wait_for(lambda: int(psql("SELECT count(*) FROM checks")) == before + 1)
    assert psql(f"SELECT test_note IS NULL FROM checks WHERE request_id = '{body['request_id']}'") == "t"


def test_6_a_stopped_database_never_slows_verify_and_a_reload_brings_it_back(site):
    postgres = site["container"]("postgres")
    sh("docker", "stop", "-t", "5", postgres)
    try:
        timings = []
        for i in range(3):
            status, _, seconds = site["api"]("/verify", {"text": f"Ranchi is in Jharkhand, number {i}."})
            assert status == 200
            timings.append(seconds)
        assert max(timings) < 2.0, timings                 # the writer's problem, never the request's
        assert wait_for(lambda: site["api"]("/health")[1]["database"] == "down", 30)
        status, health, _ = site["api"]("/health")
        assert status == 200 and health["database_dropped"] >= 1
        assert "db:       down" in site["deploy"]("status").stdout
    finally:
        result = site["deploy"]("reload")                  # starts postgres again, then the core
    assert result.returncode == 0, result.stderr
    assert "db:       healthy" in site["deploy"]("status").stdout
    assert wait_for(lambda: site["api"]("/health")[1]["database"] == "ok", 30)


def test_7_a_missing_database_secret_skips_the_database_not_the_api(site):
    key = site["home"] / "secrets" / "api" / "checklog_hmac_key"
    as_root("mv", str(key), str(key) + ".away")
    try:
        result = site["deploy"]("reload")
        assert result.returncode == 0, result.stderr          # question 2: a warning, exit 0
        assert "warning: database:" in result.stderr and "checklog_hmac_key is missing" in result.stderr
        status = site["deploy"]("status").stdout
        assert "api:      healthy" in status and "last deploy said" in status
    finally:
        as_root("mv", str(key) + ".away", str(key))
    assert site["deploy"]("reload").returncode == 0
