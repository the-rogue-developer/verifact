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
        if name == "api":
            assert service["image"].endswith(":${IMAGE_TAG:?IMAGE_TAG is set by deploy.sh}")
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


def test_no_secret_values_in_the_deploy_files():
    for path in DEPLOY.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"hf_[A-Za-z0-9]{30,}", text), path
        assert not re.search(r"^HF_TOKEN=\S", text, re.M), path


# ---- deploy.sh --------------------------------------------------------------------------------------

FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "docker $*" >>"$FAKE/calls"
args=" $* "
if [[ "$args" == *" compose "* ]]; then
  # Like the real one: compose fails at start if it can't read its working directory.
  ls . >/dev/null 2>&1 || { echo "docker compose: stat .: permission denied" >&2; exit 1; }
  case "$args" in
    *" ps -q api "*) echo cid ;;
    *" pull "*) [[ " $(cat "$FAKE/missing_images" 2>/dev/null) " == *" $IMAGE_TAG "* ]] && exit 1 ;;
    *" up -d "*) echo "$IMAGE_TAG" >"$FAKE/running" ;;
  esac
  exit 0
fi
if [[ "$1" == inspect ]]; then
  tag="$(cat "$FAKE/running" 2>/dev/null)"
  if [[ "$*" == *RestartCount* ]]; then
    [[ " $(cat "$FAKE/crashloop" 2>/dev/null) " == *" $tag "* ]] && echo 5 || echo 0
  elif [[ " $(cat "$FAKE/unhealthy" "$FAKE/crashloop" 2>/dev/null | tr '\n' ' ') " == *" $tag "* ]]; then
    echo starting                  # a crash-looping container never reports healthy either
  else echo healthy; fi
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
               "HEALTH_TIMEOUT": "2", "HEALTH_INTERVAL": "1"}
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

    run.state, run.calls, run.fake = state, calls, fake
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
                                     "reload"])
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
