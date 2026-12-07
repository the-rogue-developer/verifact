"""The production deployment (deploy/): the compose settings, the Caddyfile, and deploy.sh's health-gated
rollback. deploy.sh runs against fake `docker` and `git` commands, so no server or network is needed."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from verifact.serving.loader import check_serving_config, load_serving_config

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
COMPOSE = yaml.safe_load((DEPLOY / "docker-compose.yml").read_text(encoding="utf-8"))
A, B, C = "a" * 40, "b" * 40, "c" * 40
DB_PASSWORD = "s3cret-db-password-for-the-test"


# ---- compose and Caddyfile -------------------------------------------------------------------------

def test_only_caddy_is_reachable_from_outside():
    published = {name for name, service in COMPOSE["services"].items() if service.get("ports")}
    assert published == {"caddy"}
    assert sorted(COMPOSE["services"]["caddy"]["ports"]) == ["443:443", "80:80"]


def test_the_api_trusts_forwarded_addresses_from_caddy_only():
    caddy_ip = COMPOSE["services"]["caddy"]["networks"]["edge"]["ipv4_address"]
    command = COMPOSE["services"]["api"]["command"]
    assert "--proxy-headers" in command
    assert command[command.index("--forwarded-allow-ips") + 1] == caddy_ip
    caddyfile = (DEPLOY / "Caddyfile").read_text(encoding="utf-8")
    assert "reverse_proxy api:8000" in caddyfile
    assert "header_up X-Forwarded-For {remote_host}" in caddyfile   # replaced, never appended


def test_caddy_serves_the_page_from_the_deployed_commit_with_a_memory_cap():
    caddy = COMPOSE["services"]["caddy"]
    assert "../web:/srv/web:ro" in caddy["volumes"]          # from git, read-only; never edited on the server
    assert caddy["mem_limit"] == "128m"
    assert (ROOT / "web" / "index.html").is_file()


def test_caddyfile_routes_only_the_page_paths_to_files():
    caddyfile = (DEPLOY / "Caddyfile").read_text(encoding="utf-8")
    matcher = re.search(r"^\s*@page path (.+)$", caddyfile, re.M).group(1).split()
    assert matcher == ["/", "/assets/*", "/favicon.svg", "/robots.txt"]
    # Exactly these: /verify, /health, /version, /docs, /redoc, /openapi.json all fall through to the API.
    fallback = caddyfile.index("\thandle {")          # the catch-all block that proxies to the API
    page_block = caddyfile[caddyfile.index("handle @page {"):fallback]
    assert "Content-Security-Policy" in page_block and "file_server" in page_block
    csp = re.search(r'Content-Security-Policy "([^"]+)"', page_block).group(1)
    assert "default-src 'none'" in csp and "connect-src 'self'" in csp and "unsafe" not in csp
    api_block = caddyfile[fallback:]
    assert "reverse_proxy api:8000" in api_block and "Content-Security-Policy" not in api_block


def test_caddy_never_logs_the_api_key():
    # Caddy's access log records request headers and redacts only Cookie/Authorization by itself. Checked
    # with the pinned caddy image: without this filter X-Api-Key appeared in clear text in every log line.
    caddyfile = (DEPLOY / "Caddyfile").read_text(encoding="utf-8")
    log_block = caddyfile[caddyfile.index("\tlog {"):]
    assert "format filter" in log_block and "wrap json" in log_block
    assert "request>headers>X-Api-Key delete" in log_block    # Go canonicalises X-API-Key to X-Api-Key


def test_images_are_pinned():
    for name, service in COMPOSE["services"].items():
        if name in ("api", "bot"):      # our images: the deployed commit's tag
            assert service["image"].endswith(f"/verifact-{name}:${{IMAGE_TAG:?IMAGE_TAG is set by deploy.sh}}")
        else:
            assert re.search(r"@sha256:[0-9a-f]{64}$", service["image"]), name


def test_production_settings_load_and_fit_the_host():
    env = COMPOSE["services"]["api"]["environment"]["VERIFACT_SET"].replace("${VERIFACT_SET_EXTRA:-}", "")
    overrides = [item for item in env.split(";") if item.strip()]
    cfg = load_serving_config(ROOT / "configs" / "serving.yaml", overrides)
    check_serving_config(cfg)
    serving, limits = cfg["serving"], cfg["api"]["rate_limits"]
    assert (serving["threads"], serving["max_concurrent_inference"], serving["max_queue"]) == (2, 1, 2)
    # 5/minute per IP (M5): mobile carriers share one address among many users; overload is max_queue's job.
    assert limits["anonymous"] == ["5/minute", "200/day"]
    assert limits["api_key"] == ["600/minute", "20000/day"]
    # The last request allowed to wait must start before the timeout: running + queued, at ~8 s each.
    assert (serving["max_concurrent_inference"] + serving["max_queue"]) * 8 <= serving["request_timeout_s"]


def test_the_bot_is_off_by_default_and_locked_down():
    bot = COMPOSE["services"]["bot"]
    assert bot["profiles"] == ["bot"]                  # only with COMPOSE_PROFILES=bot in .env
    assert "ports" not in bot                             # long polling: nothing to publish
    assert bot["environment"] == {"VERIFACT_BOT_SET": "${VERIFACT_BOT_SET_EXTRA:-}"}   # config only, no secrets
    assert bot["secrets"] == ["telegram_bot_token", "bot_api_key"]
    # Files, never `environment:`: compose writes an environment secret INTO the container, which
    # read_only forbids (the 2026-12-07 incident). A file secret is a read-only bind mount.
    for name in ("telegram_bot_token", "bot_api_key"):
        assert COMPOSE["secrets"][name] == {"file": f"${{VERIFACT_SECRETS_DIR:-/opt/verifact/secrets}}/{name}"}
    # The secret files are owned by the bot's uid, so it must be the image's uid, pinned in both places.
    uid = re.search(r"useradd --uid (\d+)", (ROOT / "Dockerfile.bot").read_text(encoding="utf-8")).group(1)
    assert bot["user"] == f"{uid}:{uid}"
    assert re.search(rf'BOT_UID="\$\{{VERIFACT_BOT_UID:-{uid}\}}"', (DEPLOY / "deploy.sh").read_text(encoding="utf-8"))
    assert bot["read_only"] is True and bot["tmpfs"] == ["/tmp:size=1m"]
    assert bot["cap_drop"] == ["ALL"] and bot["security_opt"] == ["no-new-privileges:true"]
    assert bot["mem_limit"] == "128m" and bot["restart"] == "unless-stopped"
    bot_cfg = yaml.safe_load((ROOT / "configs" / "bot.yaml").read_text(encoding="utf-8"))["bot"]
    assert bot_cfg["heartbeat_path"].startswith("/tmp/")           # on the tmpfs: the rest is read-only
    assert bot_cfg["token_file"] == "/run/secrets/telegram_bot_token"
    assert bot_cfg["api_key_file"] == "/run/secrets/bot_api_key"
    addresses = [net["ipv4_address"] for s in COMPOSE["services"].values() for net in s["networks"].values()]
    assert len(addresses) == len(set(addresses))


def test_no_secret_values_in_the_deploy_files():
    for path in (p for p in DEPLOY.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"hf_[A-Za-z0-9]{30,}", text), path
        assert not re.search(r"\b\d{6,}:[A-Za-z0-9_-]{30,}", text), path      # a Telegram bot token
        assert not re.search(r"^(HF_TOKEN|TELEGRAM_BOT_TOKEN|VERIFACT_BOT_API_KEY)=\S", text, re.M), path


def test_postgres_is_off_by_default_private_and_locked_down():
    pg = COMPOSE["services"]["postgres"]
    assert pg["profiles"] == ["db"]                       # only with db in COMPOSE_PROFILES
    assert "ports" not in pg and list(pg["networks"]) == ["data"]
    assert pg["user"] == "70:70" and pg["read_only"] is True
    assert pg["cap_drop"] == ["ALL"] and pg["security_opt"] == ["no-new-privileges:true"]
    assert pg["mem_limit"] == "128m" and pg["restart"] == "unless-stopped"
    assert sorted(pg["tmpfs"]) == ["/tmp:size=8m", "/var/run/postgresql:size=1m"]
    # Since Postgres 18 the data lives in /var/lib/postgresql/<major>/docker: mount the parent.
    assert "pg-data:/var/lib/postgresql" in pg["volumes"]
    assert "./postgres/pg_hba.conf:/etc/postgresql/pg_hba.conf:ro" in pg["volumes"]
    settings = dict(item.split("=", 1) for item in pg["command"][1:] if item != "-c")
    assert settings["hba_file"] == "/etc/postgresql/pg_hba.conf"
    assert settings["log_min_error_statement"] == "panic"           # failing statements' text is never logged
    assert "idle_in_transaction_session_timeout" in settings
    assert pg["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/postgres_password"
    assert sorted(pg["secrets"]) == ["db_password", "postgres_password"]
    assert COMPOSE["secrets"]["postgres_password"] == {"file": "${VERIFACT_SECRETS_DIR:-/opt/verifact/secrets}/postgres_password"}
    assert COMPOSE["secrets"]["db_password"] == {"file": "${VERIFACT_SECRETS_DIR:-/opt/verifact/secrets}/api/db_password"}


def test_only_the_api_and_postgres_share_the_internal_data_network():
    data = COMPOSE["networks"]["data"]
    assert data["internal"] is True
    members = {name for name, service in COMPOSE["services"].items() if "data" in service["networks"]}
    assert members == {"api", "postgres"}


def test_the_api_never_waits_for_postgres_and_gets_its_secrets_as_a_directory():
    api = COMPOSE["services"]["api"]
    assert set(api["depends_on"]) == {"redis"}            # a database problem can't stop the API starting
    assert "secrets" not in api or "db_password" not in api["secrets"]
    serving = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    mount = f"${{VERIFACT_SECRETS_DIR:-/opt/verifact/secrets}}/api:{serving['store']['secrets_dir']}:ro"
    assert mount in api["volumes"]
    # The secret files are owned by the API's uid and group: pinned in the Dockerfile, compose and deploy.sh.
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "groupadd --gid 10001 verifact" in dockerfile and "--uid 10001 --gid 10001" in dockerfile
    assert api["user"] == "10001:10001"
    script = (DEPLOY / "deploy.sh").read_text(encoding="utf-8")
    assert 'API_UID="${VERIFACT_API_UID:-10001}"' in script and 'API_GID="${VERIFACT_API_GID:-10001}"' in script
    assert 'PG_UID="${VERIFACT_PG_UID:-70}"' in script and COMPOSE["services"]["postgres"]["user"] == "70:70"


def test_pg_hba_lets_in_only_the_owner_on_the_socket_and_the_api_from_the_data_network():
    rules = [line.split() for line in (DEPLOY / "postgres" / "pg_hba.conf").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    subnet = COMPOSE["networks"]["data"]["ipam"]["config"][0]["subnet"]
    assert rules[0] == ["local", "all", "verifact", "trust"]
    assert rules[1] == ["host", "verifact", "verifact_app", subnet, "scram-sha-256"]
    assert all(rule[-1] == "reject" for rule in rules[2:]) and len(rules) == 5
    import ipaddress
    api_ip = COMPOSE["services"]["api"]["networks"]["data"]["ipv4_address"]
    assert ipaddress.ip_address(api_ip) in ipaddress.ip_network(subnet)


def test_the_nightly_timer_survives_a_vm_that_was_off():
    timer = (DEPLOY / "systemd" / "verifact-nightly.timer").read_text(encoding="utf-8")
    service = (DEPLOY / "systemd" / "verifact-nightly.service").read_text(encoding="utf-8")
    assert "Persistent=true" in timer and "OnCalendar=*-*-* 02:30:00 Asia/Kolkata" in timer
    assert "RandomizedDelaySec=15min" in timer
    assert "User=deploy" in service and "ExecStart=/opt/verifact/deploy.sh nightly" in service
    assert "NoNewPrivileges=yes" in service and "UMask=0077" in service


# ---- deploy.sh --------------------------------------------------------------------------------------

FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "docker $*" >>"$FAKE/calls"
args=" $* "
if [[ "$args" == *" compose "* ]]; then
  # Like the real one: compose fails at start if it can't read its working directory.
  ls . >/dev/null 2>&1 || { echo "docker compose: stat .: permission denied" >&2; exit 1; }
  case "$args" in
    *" ps -q api "*) echo cid ;;
    *" ps -q bot "*) [[ -f "$FAKE/bot_running" ]] && echo botcid ;;
    *" ps -q postgres "*) [[ -f "$FAKE/pg_running" ]] && echo pgcid ;;
    *" config --services "*)       # compose reads COMPOSE_PROFILES from .env
      printf 'caddy\napi\nredis\n'
      grep -Eq '^COMPOSE_PROFILES=.*\bbot\b' "$VERIFACT_HOME/.env" && echo bot
      grep -Eq '^COMPOSE_PROFILES=.*\bdb\b' "$VERIFACT_HOME/.env" && echo postgres ;;
    *" up -d postgres "*) [[ -f "$FAKE/pg_up_fails" ]] && exit 1; touch "$FAKE/pg_running" ;;
    *" exec -T postgres psql "*)   # records what psql was given; "applies" a migration's ledger row
      echo "psql $*" >>"$FAKE/psql_calls"
      input=""; [[ "$args" == *" -f - "* ]] && input="$(cat)"
      printf '%s\n' "$input" >>"$FAKE/psql_input"
      [[ -f "$FAKE/psql_fails" ]] && exit 1
      [[ -f "$FAKE/migration_fails" && "$input" == *"INSERT INTO schema_migrations"* ]] && exit 1
      sed -nE "s/^INSERT INTO schema_migrations .* VALUES \(([0-9]+), '[^']*', '([0-9a-f]+)'\);$/\1 \2/p" \
        <<<"$input" >>"$FAKE/applied"
      # Feedback (M4, PR B): the export's cutoff and rows, how many rows were marked, the review's count.
      [[ -f "$FAKE/export_fails" && "$input" == *json_build_object* ]] && exit 1
      [[ "$args" == *"SELECT now()"* ]] && echo "2026-12-06 10:00:00.5+00"
      [[ "$input" == *json_build_object* ]] && cat "$FAKE/export_rows" 2>/dev/null
      [[ "$input" == *"SET review_status = 'exported'"* ]] && grep -c . "$FAKE/export_rows"
      [[ "$input" == *"reviewed_at = now()"* ]] && cat "$FAKE/review_count" 2>/dev/null
      [[ "$args" == *"SELECT version"* ]] && cat "$FAKE/applied" 2>/dev/null ;;
    *" exec -T postgres pg_dump "*) [[ -f "$FAKE/dump_fails" ]] && exit 1; echo "PGDMP fake dump" ;;
    *" exec -T postgres pg_restore "*) cat >/dev/null; [[ -f "$FAKE/dump_bad" ]] && exit 1 ;;
    *" pull "*) [[ " $(cat "$FAKE/missing_images" 2>/dev/null) " == *" $IMAGE_TAG "* ]] && exit 1 ;;
    *" up -d bot "*)               # bot_up_fails: a compose-level error, like the 2026-12-07 incident
      [[ " $(cat "$FAKE/bot_up_fails" 2>/dev/null) " == *" $IMAGE_TAG "* ]] && exit 1
      echo "$IMAGE_TAG" >"$FAKE/bot_running" ;;
    *" up -d "*) echo "$IMAGE_TAG" >"$FAKE/running" ;;
  esac
  exit 0
fi
if [[ "$1 $2" == "image inspect" ]]; then   # present_images: already on the host, so not pulled
  [[ " $(cat "$FAKE/present_images" 2>/dev/null) " == *" ${3##*:} "* ]]; exit
fi
if [[ "$1" == rm ]]; then
  [[ "$*" == *botcid* ]] && rm -f "$FAKE/bot_running"
  [[ "$*" == *pgcid* ]] && rm -f "$FAKE/pg_running"
  exit 0
fi
if [[ "$1" == inspect && "$*" == *pgcid* ]]; then
  if [[ "$*" == *RestartCount* ]]; then echo 0; elif [[ -f "$FAKE/pg_unhealthy" ]]; then echo starting; else echo healthy; fi
  exit 0
fi
if [[ "$1" == inspect ]]; then
  tag="$(cat "$FAKE/running" 2>/dev/null)"
  prefix=""; [[ "$*" == *botcid* ]] && { prefix="bot_"; tag="$(cat "$FAKE/bot_running" 2>/dev/null)"; }
  if [[ "$*" == *RestartCount* ]]; then
    [[ " $(cat "$FAKE/${prefix}crashloop" 2>/dev/null) " == *" $tag "* ]] && echo 5 || echo 0
  elif [[ " $(cat "$FAKE/${prefix}unhealthy" "$FAKE/${prefix}crashloop" 2>/dev/null | tr '\n' ' ') " == *" $tag "* ]]; then
    echo starting                  # a crash-looping container never reports healthy either
  else echo healthy; fi
fi
if [[ "$1" == ps ]]; then          # docker ps -aq --filter ...service=<name>: that service's container
  [[ "$*" == *service=bot* && -f "$FAKE/bot_running" ]] && echo botcid
  [[ "$*" == *service=postgres* && -f "$FAKE/pg_running" ]] && echo pgcid
fi
exit 0
"""

FAKE_GIT = r"""#!/usr/bin/env bash
echo "git $*" >>"$FAKE/calls"
shift 2   # -C <repo>
case "$1" in
  fetch) exit 0 ;;
  rev-parse) [[ -f "$FAKE/head" ]] && cat "$FAKE/head" || exit 1 ;;
  cat-file) [[ "$3" != "${FAKE_UNKNOWN_COMMIT:-none}^{commit}" ]] ;;
  checkout) echo "$4" >"$FAKE/head" ;;
  diff) exit 0 ;;
esac
"""


def find_bash() -> str | None:
    if os.name == "nt":   # Git Bash can't take Windows paths in PATH; CI runs these on Linux
        return None
    return shutil.which("bash") if shutil.which("flock") else None


BASH = find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="needs bash and flock (Linux)")


@pytest.fixture
def server(tmp_path):
    fake, home, bin_dir = tmp_path / "fake", tmp_path / "home", tmp_path / "bin"
    for folder in (fake, home / "repo", bin_dir):
        folder.mkdir(parents=True)
    (home / ".env").write_text("VERIFACT_DOMAIN=x.example\n", encoding="utf-8")
    for name, body in (("docker", FAKE_DOCKER), ("git", FAKE_GIT)):
        path = bin_dir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def run(*command: str, ssh: str | None = None, locked_dir: Path | None = None,
            **settings: str) -> subprocess.CompletedProcess:
        for name, value in settings.items():
            (fake / name).write_text(value, encoding="utf-8")
        env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE": str(fake), "VERIFACT_HOME": str(home),
               "HEALTH_TIMEOUT": "2", "BOT_HEALTH_TIMEOUT": "2", "DB_HEALTH_TIMEOUT": "2", "HEALTH_INTERVAL": "1",
               # the secret files' owners: this user, in tests
               "VERIFACT_BOT_UID": str(os.getuid()), "VERIFACT_PG_UID": str(os.getuid()),
               "VERIFACT_API_UID": str(os.getuid()), "VERIFACT_API_GID": str(os.getgid())}
        if ssh is not None:        # as the CI key runs it: command="/opt/verifact/deploy.sh --ci"
            env["SSH_ORIGINAL_COMMAND"] = ssh
            command = ("--ci",)
        argv = [BASH, str(DEPLOY / "deploy.sh"), *command]
        if locked_dir is not None:
            # Start inside a directory this user can't read, as `sudo -u deploy` from /home/azureuser
            # does. A process can't chdir into a mode-000 directory, so enter it first, then lock it.
            locked_dir.chmod(0o700)
            argv =[BASH, "-c", 'cd "$1" && chmod 000 . && shift && exec "$@"', "_", str(locked_dir), *argv]
        return subprocess.run(argv, env=env, capture_output=True, text=True)

    def state(name: str) -> str | None:
        path = home / "state" / name
        return path.read_text(encoding="utf-8").strip() if path.exists() else None

    def calls() -> str:
        return (fake / "calls").read_text(encoding="utf-8") if (fake / "calls").exists() else ""

    def env_file(text: str) -> None:
        (home / ".env").write_text("VERIFACT_DOMAIN=x.example\n" + text, encoding="utf-8")

    def secrets(mode: int = 0o400, skip: str = "", empty: str = "") -> None:
        folder = home / "secrets"
        folder.mkdir(mode=0o700, exist_ok=True)
        for name in ("telegram_bot_token", "bot_api_key"):
            path = folder / name
            if path.exists():
                path.chmod(0o600)
                path.unlink()
            if name != skip:
                path.write_text("" if name == empty else "fake-value", encoding="utf-8")
                path.chmod(mode)

    def db_secrets(skip: str = "", modes: dict | None = None, folder_mode: int = 0o711) -> None:
        """The database's three files, as docs/deploy.md step 12 makes them (owned by this user in tests)."""
        folder = home / "secrets"
        folder.mkdir(mode=0o700, exist_ok=True)
        (folder / "api").mkdir(exist_ok=True)
        (folder / "api").chmod(0o700)
        wanted = {"postgres_password": 0o400, "api/db_password": 0o440, "api/checklog_hmac_key": 0o400}
        wanted.update(modes or {})
        for name, mode in wanted.items():
            path = folder / name
            if path.exists():
                path.chmod(0o600)
                path.unlink()
            if name != skip:
                path.write_text(DB_PASSWORD if name == "api/db_password" else "fake-value", encoding="utf-8")
                path.chmod(mode)
        (folder / "api").chmod(folder_mode)

    def migrations(*extra: tuple[str, str]) -> None:
        """The real migrations in the checked-out repo (the fake git doesn't check anything out)."""
        target = home / "repo" / "deploy" / "migrations"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(DEPLOY / "migrations", target)
        for name, text in extra:
            (target / name).write_text(text, encoding="utf-8")

    def read(name: str) -> str:
        return (fake / name).read_text(encoding="utf-8") if (fake / name).exists() else ""

    run.state, run.calls, run.fake, run.env_file, run.secrets = state, calls, fake, env_file, secrets
    run.db_secrets, run.migrations, run.read, run.home = db_secrets, migrations, read, home
    return run


@needs_bash
def test_deploys_then_keeps_the_previous_commit_for_rollback(server):
    assert server("deploy", A).returncode == 0
    assert (server.state("current"), server.state("previous")) == (A, None)
    assert server(ssh=f"deploy {B}").returncode == 0          # the forced-command path used by CI
    assert (server.state("current"), server.state("previous")) == (B, A)
    assert "pull --quiet api" in server.calls()
    rollback = server(ssh="rollback")
    assert rollback.returncode == 0, rollback.stderr
    assert (server.state("current"), server.state("previous")) == (A, B)


@needs_bash
def test_an_unhealthy_deploy_rolls_back_and_fails(server):
    assert server("deploy", A).returncode == 0
    result = server("deploy", B, unhealthy=f"sha-{B[:12]}")
    assert result.returncode == 1
    assert "rolled back" in result.stderr
    assert (server.state("current"), server.state("previous")) == (A, None)
    assert (server.fake / "running").read_text().strip() == f"sha-{A[:12]}"   # A's image runs again


@needs_bash
def test_a_crash_looping_api_fails_fast_and_rolls_back(server):
    assert server("deploy", A).returncode == 0
    result = server("deploy", C, crashloop=f"sha-{C[:12]}")
    assert result.returncode == 1 and "restarted more than" in result.stderr
    assert server.state("current") == A


@needs_bash
def test_a_missing_image_or_commit_never_replaces_the_running_one(server):
    assert server("deploy", A).returncode == 0
    assert server("deploy", B, missing_images=f"sha-{B[:12]}").returncode == 1
    assert server.state("current") == A


@needs_bash
def test_first_deploy_failure_has_nothing_to_roll_back_to(server):
    result = server("deploy", A, unhealthy=f"sha-{A[:12]}")
    assert result.returncode == 1 and "no previous commit" in result.stderr
    assert server.state("current") is None


@needs_bash
@pytest.mark.parametrize("command", [f"deploy {A}; rm -rf /", "deploy main", f"deploy {A[:12]}",
                                     "shell", f"deploy {A} extra", "rollback", "", "flush-cache", "stop-api",
                                     "reload", "backup", "nightly", "export-feedback", "review accepted 1"])
def test_the_ci_key_can_only_deploy_roll_back_or_look(server, command):
    result = server(ssh=command)
    assert result.returncode == 1
    assert " pull " not in server.calls()
    assert server.state("current") is None


@needs_bash
@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root can read any directory")
def test_runs_from_a_directory_the_deploy_user_cannot_read(server, tmp_path):
    # `sudo -u deploy /opt/verifact/deploy.sh` from /home/azureuser (mode 750) failed on the first real
    # deploy: docker compose could not stat the working directory. deploy.sh must cd to its home first.
    admin_home = tmp_path / "azureuser"
    admin_home.mkdir()
    try:
        result = server("deploy", A, locked_dir=admin_home)
        assert result.returncode == 0, result.stderr
        assert server.state("current") == A
        status = server("status", locked_dir=admin_home)
        assert status.returncode == 0 and "api:      healthy" in status.stdout, status.stderr
    finally:
        admin_home.chmod(0o700)     # so pytest can delete it


@needs_bash
def test_the_admin_can_run_the_maintenance_commands(server):
    assert server("deploy", A).returncode == 0
    assert server("flush-cache").returncode == 0
    assert "redis-cli FLUSHALL" in server.calls()
    status = server("status")
    assert status.returncode == 0 and A in status.stdout and "healthy" in status.stdout


# ---- the Telegram bot (M5) ----------------------------------------------------------------------------

BOT_ENV = "COMPOSE_PROFILES=bot\n"


def order(calls: str, *fragments: str) -> list[int]:
    return [calls.index(fragment) for fragment in fragments]


@needs_bash
def test_without_the_profile_the_bot_is_neither_pulled_nor_started(server):
    assert server("deploy", A).returncode == 0
    calls = server.calls()
    assert "pull --quiet api" in calls and "pull --quiet bot" not in calls and "up -d bot" not in calls
    assert "up -d --remove-orphans redis api caddy" in calls
    assert "bot:      not enabled" in server("status").stdout


@needs_bash
def test_the_core_is_started_and_healthy_before_the_bot_starts(server):
    server.env_file(BOT_ENV)
    server.secrets()
    result = server("deploy", A)
    assert result.returncode == 0, result.stderr
    calls = server.calls()
    core, bot = order(calls, "up -d --remove-orphans redis api caddy", "up -d bot")
    assert core < bot
    # The bot is never part of the core's `up`: a failing bot can't interrupt redis, api or caddy.
    assert "up -d --remove-orphans redis api caddy bot" not in calls
    assert result.stderr.index("api healthy") < result.stderr.index("starting bot") < result.stderr.index("bot healthy")
    assert "bot:      healthy" in server("status").stdout


@needs_bash
def test_images_already_on_the_host_are_not_pulled_again(server):
    server.env_file(BOT_ENV)
    server.secrets()
    assert server("deploy", A, present_images=f"sha-{A[:12]}").returncode == 0
    assert " pull " not in server.calls()


@needs_bash
@pytest.mark.parametrize("fault, message", [("bot_crashloop", "the bot container restarted more than"),
                                            ("bot_unhealthy", "bot not healthy after 2 s"),
                                            ("bot_up_fails", "its bot failed")])
def test_on_deploy_a_release_whose_bot_fails_is_rolled_back(server, fault, message):
    server.env_file(BOT_ENV)
    server.secrets()
    assert server("deploy", A).returncode == 0
    result = server("deploy", B, **{fault: f"sha-{B[:12]}"})
    assert result.returncode == 1 and message in result.stderr, result.stderr
    assert "the API of " in result.stderr and f"rolled back to {A}" in result.stderr
    assert server.state("current") == A
    assert (server.fake / "running").read_text().strip() == f"sha-{A[:12]}"
    assert (server.fake / "bot_running").read_text().strip() == f"sha-{A[:12]}"     # A's bot runs again


@needs_bash
def test_a_bot_failing_on_both_releases_is_blamed_on_its_setup_and_stopped(server):
    server.env_file(BOT_ENV)
    server.secrets()
    assert server("deploy", A).returncode == 0
    result = server("deploy", B, bot_crashloop=f"sha-{A[:12]} sha-{B[:12]}")
    assert result.returncode == 1
    assert "its API is healthy, but its bot fails too: the cause is the bot's setup" in result.stderr
    assert "docker rm -f botcid" in server.calls() and not (server.fake / "bot_running").exists()
    assert server.state("current") == A and (server.fake / "running").read_text().strip() == f"sha-{A[:12]}"


@needs_bash
@pytest.mark.parametrize("fault", ["bot_crashloop", "bot_up_fails"])
def test_on_reload_a_failing_bot_is_stopped_and_the_api_keeps_running(server, fault):
    assert server("deploy", A).returncode == 0
    server.env_file(BOT_ENV)
    server.secrets()
    result = server("reload", **{fault: f"sha-{A[:12]}"})
    assert result.returncode == 1
    assert "The API is up and the bot is stopped" in result.stderr
    calls = server.calls()
    assert calls.rindex("up -d --remove-orphans redis api caddy") < calls.rindex("up -d bot")
    assert not (server.fake / "bot_running").exists()
    assert server.state("current") == A and "api:      healthy" in server("status").stdout


@needs_bash
@pytest.mark.parametrize("secrets, problem", [({"skip": "bot_api_key"}, "bot_api_key is missing"),
                                              ({"empty": "telegram_bot_token"}, "telegram_bot_token is empty"),
                                              ({"mode": 0o644}, "with mode 400 (it is: uid")])
def test_bad_secret_files(server, secrets, problem):
    assert server("deploy", A).returncode == 0
    server.env_file(BOT_ENV)
    server.secrets(**secrets)
    # deploy: refused before anything changes.
    result = server("deploy", B)
    assert result.returncode == 1 and problem in result.stderr and "nothing was changed" in result.stderr
    assert server.state("current") == A and f"sha-{B[:12]}" not in server.calls()
    # reload: the core is applied, the bot is not started, exit 1.
    result = server("reload")
    assert result.returncode == 1 and problem in result.stderr and "The API is up" in result.stderr
    assert "up -d bot" not in server.calls()


@needs_bash
def test_turning_the_bot_on_and_off_with_reload(server):
    assert server("deploy", A).returncode == 0
    server.env_file(BOT_ENV)
    server.secrets()
    result = server("reload")
    assert result.returncode == 0, result.stderr
    assert "up -d bot" in server.calls() and (server.fake / "bot_running").exists()
    server.env_file("")                                  # profile removed: compose would leave it running
    result = server("reload")
    assert result.returncode == 0 and "removing the bot container (the bot is not enabled)" in result.stderr
    assert "docker rm -f botcid" in server.calls()


@needs_bash
def test_secrets_left_in_env_are_flagged(server):
    server.env_file(BOT_ENV + "TELEGRAM_BOT_TOKEN=old\n")
    server.secrets()
    result = server("deploy", A)
    assert result.returncode == 0
    assert "TELEGRAM_BOT_TOKEN is still set in .env but no longer used" in result.stderr
    assert "old" not in result.stderr.replace("no longer", "")


# ---- the database (M4) ---------------------------------------------------------------------------------

DB_ENV = "COMPOSE_PROFILES=db\n"


def migration_sha(name: str) -> str:
    import hashlib
    return hashlib.sha256((DEPLOY / "migrations" / name).read_bytes()).hexdigest()


@needs_bash
def test_without_the_db_profile_postgres_is_left_alone(server):
    result = server("deploy", A)
    assert result.returncode == 0
    calls = server.calls()
    assert "up -d postgres" not in calls and "exec -T postgres" not in calls
    assert "warning: database" not in result.stderr
    assert "db:       not enabled" in server("status").stdout


@needs_bash
def test_postgres_starts_alone_then_migrations_and_password_then_the_core(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    server.migrations()
    result = server("deploy", A)
    assert result.returncode == 0, result.stderr
    calls = server.calls()
    up_db, first_psql, core = order(calls, "up -d postgres", "exec -T postgres psql", "up -d --remove-orphans redis api caddy")
    assert up_db < first_psql < core
    assert "postgres" not in calls[core:].splitlines()[0]          # never part of the core's `up`
    psql = server.read("psql_input")
    sha = migration_sha("0001_check_log.sql")
    assert "CREATE TABLE checks" in psql
    assert f"INSERT INTO schema_migrations (version, name, sha256) VALUES (1, '0001_check_log.sql', '{sha}');" in psql
    assert psql.index("CREATE TABLE checks") < psql.index("ALTER ROLE verifact_app WITH LOGIN PASSWORD :'pw'")
    assert " -1 -f -\n" in server.read("psql_calls")             # each migration in one transaction
    assert "applying migration 0001_check_log.sql" in result.stderr
    # The password is read inside the container: never in an argument, the input, a log or the output.
    for text in (calls, psql, server.read("psql_calls"), result.stderr, result.stdout):
        assert DB_PASSWORD not in text
    assert "db:       healthy" in server("status").stdout


@needs_bash
def test_applied_migrations_are_not_run_again_and_a_changed_one_is_refused(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    server.migrations()
    assert server("deploy", A).returncode == 0
    result = server("deploy", B)
    assert result.returncode == 0 and "applying migration" not in result.stderr
    (server.fake / "applied").write_text("1 " + "0" * 64 + "\n", encoding="utf-8")   # someone edited 0001
    result = server("deploy", C)
    assert result.returncode == 0                                                     # the API still deploys
    assert "0001_check_log.sql was changed after it was applied" in result.stderr
    assert "warning: database: migrations failed" in result.stderr and server.state("current") == C
    assert "running, but the last deploy said: migrations failed" in server("status").stdout


@needs_bash
@pytest.mark.parametrize("setup, message", [
    ({"pg_up_fails": "x"}, "postgres could not be started"),
    ({"pg_unhealthy": "x"}, "postgres is not healthy"),
    ({"migration_fails": "x"}, "migrations failed"),
    ({"secrets": {"skip": "api/checklog_hmac_key"}}, "checklog_hmac_key is missing"),
    ({"secrets": {"modes": {"api/db_password": 0o444}}}, "db_password must be uid"),
    ({"secrets": {"modes": {"postgres_password": 0o644}}}, "postgres_password must be uid"),
    ({"secrets": {"folder_mode": 0o700}}, "api must have mode 711"),
])
def test_a_database_problem_never_fails_or_rolls_back_a_deploy(server, setup, message):
    assert server("deploy", A).returncode == 0                      # running, without the database
    server.env_file(DB_ENV)
    server.db_secrets(**setup.pop("secrets", {}))
    server.migrations()
    result = server("deploy", B, **setup)
    assert result.returncode == 0, result.stderr                    # question 2: exit 0 with a warning
    assert "warning: database: " in result.stderr and message in result.stderr
    assert "The API runs without the check log" in result.stderr and "rolling back" not in result.stderr
    assert server.state("current") == B and (server.fake / "running").read_text().strip() == f"sha-{B[:12]}"
    assert "deployed, but the database:" in result.stderr
    assert "db:       " in server("status").stdout and "db:       healthy" not in server("status").stdout


@needs_bash
def test_reload_sets_the_password_again_for_a_rotation(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    server.migrations()
    assert server("deploy", A).returncode == 0
    assert server("reload").returncode == 0
    assert server.read("psql_input").count("ALTER ROLE verifact_app WITH LOGIN PASSWORD") == 2


@needs_bash
def test_turning_the_database_off_removes_its_container_but_not_its_data(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    server.env_file("")
    result = server("reload")
    assert result.returncode == 0 and "removing the postgres container" in result.stderr
    assert "docker rm -f pgcid" in server.calls() and " volume " not in server.calls()


# ---- backups ------------------------------------------------------------------------------------------

@needs_bash
def test_backup_writes_a_checked_private_dump(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("backup")
    assert result.returncode == 0, result.stderr
    backups = server.home / "backups"
    (dump,) = backups.glob("verifact-*.dump")
    assert dump.read_text() == "PGDMP fake dump\n"
    assert oct(backups.stat().st_mode & 0o777) == "0o700" and oct(dump.stat().st_mode & 0o777) == "0o600"
    assert "pg_restore --list" in server.calls() and not list(backups.glob(".*partial"))


@needs_bash
@pytest.mark.parametrize("fault", ["dump_fails", "dump_bad"])
def test_a_failed_or_unreadable_dump_leaves_no_backup_behind(server, fault):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("backup", **{fault: "x"})
    assert result.returncode == 1 and "no new backup" in result.stderr
    assert not list((server.home / "backups").iterdir())


@needs_bash
def test_old_backups_go_but_the_newest_three_always_stay(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    backups = server.home / "backups"
    backups.mkdir(mode=0o700)
    now = __import__("time").time()
    ages = {"verifact-old1.dump": 30, "verifact-old2.dump": 20, "verifact-old3.dump": 10, "verifact-new.dump": 2}
    for name, days in ages.items():
        (backups / name).write_text("x")
        os.utime(backups / name, (now - days * 86400, now - days * 86400))
    assert server("backup").returncode == 0
    left = sorted(p.name for p in backups.glob("verifact-*.dump"))
    # newest three: today's, new (2 days), old3 (10 days, kept because it is among the three); the rest go
    assert len(left) == 3 and "verifact-new.dump" in left and "verifact-old3.dump" in left
    assert "verifact-old1.dump" not in left and "verifact-old2.dump" not in left


@needs_bash
def test_a_vm_that_was_off_keeps_its_last_backups(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    backups = server.home / "backups"
    backups.mkdir(mode=0o700)
    now = __import__("time").time()
    for name, days in {"verifact-a.dump": 12, "verifact-b.dump": 11}.items():
        (backups / name).write_text("x")
        os.utime(backups / name, (now - days * 86400, now - days * 86400))
    assert server("backup").returncode == 0
    assert len(list(backups.glob("verifact-*.dump"))) == 3          # older than 7 days, but among the newest 3


@needs_bash
def test_nightly_runs_retention_before_the_backup(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("nightly")
    assert result.returncode == 0, result.stderr
    psql = server.read("psql_input")
    assert "DELETE FROM checks WHERE created_at < now() - interval '1 year';" in psql
    assert psql.index("DELETE FROM check_claims") < psql.index("DELETE FROM checks")
    calls = server.calls()
    assert calls.rindex("psql") < calls.index("pg_dump")
    assert len(list((server.home / "backups").glob("verifact-*.dump"))) == 1


@needs_bash
def test_nightly_also_removes_old_feedback_text_and_rows(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("nightly")
    assert result.returncode == 0, result.stderr
    psql = server.read("psql_input")
    # Only once migration 0002 is there (a psql \if, so a database from before PR B is fine).
    assert "SELECT to_regclass('public.feedback') IS NOT NULL AS has_feedback \\gset" in psql
    assert "UPDATE feedback SET comment = NULL, text_removed_at = now()" in psql
    assert "f.created_at < now() - interval '180 days'" in psql
    assert "DELETE FROM feedback WHERE created_at < now() - interval '1 year';" in psql
    assert psql.index("DELETE FROM feedback_claims") < psql.index("DELETE FROM feedback WHERE")
    assert "feedback text older than 180 days removed" in result.stderr


@needs_bash
def test_old_feedback_exports_are_deleted_by_nightly(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    exports = server.home / "exports"
    exports.mkdir(mode=0o700)
    now = __import__("time").time()
    for name, days in {"feedback-old.jsonl": 31, "feedback-new.jsonl": 3}.items():
        (exports / name).write_text("{}\n")
        os.utime(exports / name, (now - days * 86400, now - days * 86400))
    assert server("nightly").returncode == 0
    assert sorted(p.name for p in exports.iterdir()) == ["feedback-new.jsonl"]


EXPORT_ROWS = '{"id": 7, "rating": "down", "claims": [{"claim": "Call [PHONE] now"}]}\n{"id": 9, "rating": "up"}\n'


@needs_bash
def test_export_writes_settled_votes_privately_then_marks_them(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("export-feedback", export_rows=EXPORT_ROWS)
    assert result.returncode == 0, result.stderr
    [export] = (server.home / "exports").glob("feedback-*.jsonl")
    assert export.read_text(encoding="utf-8") == EXPORT_ROWS
    assert oct(export.stat().st_mode & 0o777) == "0o600"
    assert oct((server.home / "exports").stat().st_mode & 0o777) == "0o700"
    assert "(2 votes, 2 marked exported)" in result.stderr
    psql = server.read("psql_input")
    assert psql.index("json_build_object") < psql.index("SET review_status = 'exported'")
    # The same cutoff for the rows written and the rows marked: nothing is marked that isn't in the file.
    calls = [line for line in server.read("psql_calls").splitlines() if "cutoff=" in line]
    assert len(calls) == 2 and all("cutoff=2026-12-06 10:00:00.5+00" in line for line in calls)
    # The export holds no check_id or request_id (nothing to join a vote back to the check log by hand).
    assert "'check_id'" not in psql and "'request_id'" not in psql


@needs_bash
def test_an_empty_or_failed_export_leaves_no_file_and_marks_nothing(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("export-feedback")
    assert result.returncode == 0 and "no new feedback" in result.stderr
    result = server("export-feedback", export_rows=EXPORT_ROWS, export_fails="x")
    assert result.returncode == 1 and "nothing exported" in result.stderr
    assert not list((server.home / "exports").iterdir())                 # not even a .partial file
    assert "SET review_status = 'exported'" not in server.read("psql_input")


@needs_bash
@pytest.mark.parametrize("args", [("review", "maybe", "1"), ("review", "accepted", "1;DROP TABLE feedback"),
                                  ("review", "accepted", "a,b"), ("review", "accepted"), ("review",)])
def test_review_refuses_anything_but_a_status_and_ids(server, args):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    before = server.read("psql_input")
    result = server(*args)
    assert result.returncode == 1 and "usage: review" in result.stderr
    assert server.read("psql_input") == before                           # never reached the database


@needs_bash
def test_review_marks_only_exported_votes(server):
    server.env_file(DB_ENV)
    server.db_secrets()
    assert server("deploy", A).returncode == 0
    result = server("review", "accepted", "12,15,16", review_count="2")
    assert result.returncode == 0, result.stderr
    psql = server.read("psql_input")
    assert "SET review_status = 'accepted', reviewed_at = now()" in psql
    assert "WHERE id IN (12,15,16) AND review_status <> 'new'" in psql
    assert "2 of 3 votes marked accepted" in result.stderr and "1 ids are unknown or not exported" in result.stderr
    assert server("status", "x", "y").returncode == 1                     # only review takes three words


@needs_bash
def test_no_backup_without_a_running_database(server):
    assert server("deploy", A).returncode == 0
    result = server("backup")
    assert result.returncode == 1 and "the database is not enabled" in result.stderr


def test_the_laptop_runs_the_same_postgres_as_the_server():
    laptop = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    local, server = laptop["services"]["postgres"], COMPOSE["services"]["postgres"]
    for key in ("image", "user", "command", "environment", "healthcheck", "read_only", "tmpfs", "cap_drop",
                "mem_limit"):
        assert local[key] == server[key], key
    assert local["profiles"] == ["db"] and "pg-data:/var/lib/postgresql" in local["volumes"]
    assert laptop["networks"]["data"] == COMPOSE["networks"]["data"]     # pg_hba.conf names this subnet
    assert "./secrets/api:/run/verifact-secrets:ro" in laptop["services"]["api"]["volumes"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("path", ["secrets/postgres_password", "secrets/api/db_password", "backups/verifact-x.dump",
                                  "verifact-20261207.dump", "feedback-20261214T0230Z.jsonl",
                                  "data/processed/feedback-202612141030.jsonl"])
def test_local_secrets_and_stray_dumps_are_never_committed(path):
    # Asks git itself: a pattern with a trailing comment, for example, silently matches nothing.
    result = subprocess.run(["git", "-c", "safe.directory=*", "check-ignore", "-q", path], cwd=ROOT)
    assert result.returncode == 0, f"{path} is not ignored by git"


def test_copies_of_server_data_go_to_the_private_folder_outside_the_repo():
    """Backups (and, later, feedback exports) hold other people's data. Coding tools read the repo folder, so
    every documented copy from the server lands in VERIFACT_PRIVATE_DIR, guarded against being in a repo."""
    copies = []
    for doc in (ROOT / "docs").rglob("*.md"):
        text = doc.read_text(encoding="utf-8")
        if doc.parent.name != "plans":                 # the plan names it only to rule it out
            assert "data/feedback" not in text, doc
        copies += [(doc, line) for line in text.splitlines() if line.lstrip().startswith("scp verifact-vm:")]
    assert len(copies) >= 2, "the weekly backup and feedback copies are documented"
    ops = (ROOT / "docs" / "operations.md").read_text(encoding="utf-8")
    assert '$dest = Join-Path $env:VERIFACT_PRIVATE_DIR "backups"' in ops
    assert '$dest = Join-Path $env:VERIFACT_PRIVATE_DIR "feedback"' in ops         # the weekly review (PR B)
    assert "git -C $dest rev-parse --show-toplevel" in ops          # refuses a folder inside a git repo
    for doc, line in copies:
        assert "$dest" in line, f"{doc.name}: {line.strip()}"
