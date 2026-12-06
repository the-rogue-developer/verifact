"""Caddy routing with the real, pinned Caddy image: the page's paths are served from web/ with the strict
CSP, and every API path still reaches the API unchanged (UptimeRobot and API clients depend on them).

A second Caddy container stands in for the API on the private network as `api:8000` and echoes what it
received. Needs Docker and pulls the image, so it runs only with VERIFACT_DOCKER_TESTS=1 (CI sets it):

    VERIFACT_DOCKER_TESTS=1 python -m pytest -q tests/test_caddy_routing.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8"))
IMAGE = COMPOSE["services"]["caddy"]["image"]
STUB = ':8000 {\n\trespond "stub {method} {path} xff={header.X-Forwarded-For}" 200\n}\n'

pytestmark = pytest.mark.skipif(os.environ.get("VERIFACT_DOCKER_TESTS") != "1" or shutil.which("docker") is None,
                                reason="Docker routing test: set VERIFACT_DOCKER_TESTS=1 (needs Docker)")


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def caddy(tmp_path_factory):
    run_id = uuid.uuid4().hex[:8]
    network, stub, front = f"vf-routing-{run_id}", f"vf-api-stub-{run_id}", f"vf-caddy-{run_id}"
    stub_file = tmp_path_factory.mktemp("stub") / "Caddyfile"
    stub_file.write_text(STUB, encoding="utf-8")
    docker("network", "create", network)
    try:
        docker("run", "-d", "--rm", "--name", stub, "--network", network, "--network-alias", "api",
               "-v", f"{stub_file}:/etc/caddy/Caddyfile:ro", IMAGE)
        docker("run", "-d", "--rm", "--name", front, "--network", network, "-p", "127.0.0.1::8080",
               "-e", "VERIFACT_DOMAIN=http://:8080",
               "-v", f"{ROOT / 'deploy' / 'Caddyfile'}:/etc/caddy/Caddyfile:ro",
               "-v", f"{ROOT / 'web'}:/srv/web:ro", IMAGE)
        base = "http://" + docker("port", front, "8080").splitlines()[0]
        for _ in range(60):
            try:
                if fetch(base, "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        yield base
    finally:
        subprocess.run(["docker", "rm", "-f", front, stub], capture_output=True)
        subprocess.run(["docker", "network", "rm", network], capture_output=True)


def fetch(base: str, path: str, method: str = "GET", headers: dict | None = None) -> tuple[int, dict, str]:
    data = b"{}" if method == "POST" else None
    request = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read().decode("utf-8")


@pytest.mark.parametrize("path, kind", [("/", "text/html"), ("/assets/app.js", "javascript"),
                                        ("/assets/logic.js", "javascript"), ("/assets/app.css", "text/css"),
                                        ("/favicon.svg", "image/svg+xml"), ("/robots.txt", "text/plain")])
def test_page_paths_are_files_with_the_strict_csp(caddy, path, kind):
    status, headers, body = fetch(caddy, path)
    assert status == 200 and kind in headers["Content-Type"]
    assert not body.startswith("stub ")
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert headers["Cache-Control"] == "no-cache"
    assert headers["Strict-Transport-Security"].startswith("max-age=")
    if path == "/":
        assert "<title>VeriFact" in body


@pytest.mark.parametrize("method, path", [("POST", "/verify"), ("GET", "/health"), ("GET", "/version"),
                                          ("GET", "/docs"), ("GET", "/docs/oauth2-redirect"), ("GET", "/redoc"),
                                          ("GET", "/openapi.json"), ("GET", "/index.html"), ("GET", "/no-such-path")])
def test_every_other_path_reaches_the_api_unchanged(caddy, method, path):
    status, headers, body = fetch(caddy, path, method)
    assert status == 200 and body.startswith(f"stub {method} {path} ")
    assert "Content-Security-Policy" not in headers           # /docs loads Swagger UI from a CDN
    assert headers["Strict-Transport-Security"].startswith("max-age=")


def test_a_missing_asset_is_a_404_from_the_file_server_not_the_api(caddy):
    status, _, body = fetch(caddy, "/assets/missing.js")
    assert status == 404 and not body.startswith("stub ")


def test_clients_cannot_fake_their_address_for_the_rate_limits(caddy):
    _, _, body = fetch(caddy, "/verify", "POST", {"X-Forwarded-For": "6.6.6.6"})
    assert "xff=" in body and "6.6.6.6" not in body
