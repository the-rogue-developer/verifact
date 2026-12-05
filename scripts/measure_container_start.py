"""Time the API container's cold and warm start with docker compose (Phase 3, M2).

    GIT_SHA=$(git rev-parse HEAD) docker compose build api
    python scripts/measure_container_start.py --out results/serving/docker_start.json

  * cold: the hf-cache volume is deleted first, so the bundle and the public models are downloaded.
  * warm: `docker compose restart api` with the volume kept, as after a crash or a host reboot.
Each start is timed from `docker compose up/restart` until /health returns 200. The server's own
"models_loaded" log line gives the loading part. Then one /verify request checks that the served
models answer, and /version that the image reports its commit and bundle.
Needs HF_TOKEN (a read-only token) in .env or the shell. The image must already be built.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

CLAIM = "Ranchi is the capital of Jharkhand."


def compose_env() -> dict:
    """The environment for docker compose. Compose prefers a shell variable over .env, so when .env sets
    HF_TOKEN (the read-only server token), a shell HF_TOKEN (often a write token) is removed first."""
    env = dict(os.environ)
    env_file = Path(".env")
    if env_file.is_file() and any(line.strip().startswith("HF_TOKEN=") and line.strip() != "HF_TOKEN="
                                  for line in env_file.read_text(encoding="utf-8").splitlines()):
        env.pop("HF_TOKEN", None)
    return env


def compose(*args: str, check: bool = True) -> str:
    return subprocess.run(["docker", "compose", *args], check=check, capture_output=True, text=True,
                          env=compose_env()).stdout


def get(url: str, body: dict | None = None, timeout: float = 5) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def models_loaded_seconds(since: float) -> float | None:
    """The `seconds` of the last models_loaded log line (JSON logs; the message text is never logged)."""
    logs = compose("logs", "--no-color", "--no-log-prefix", "--since", str(int(since)), "api")
    seconds = None
    for line in logs.splitlines():
        if '"models_loaded"' in line:
            try:
                seconds = json.loads(line[line.index("{"):]).get("seconds", seconds)
            except ValueError:
                pass
    return seconds


def wait_healthy(base: str, began: float, timeout_s: float) -> float:
    while time.monotonic() - began < timeout_s:
        try:
            status, body = get(f"{base}/health", timeout=2)
            if status == 200:
                return round(time.monotonic() - began, 1)
            if body.get("status") == "failed":
                raise SystemExit(f"model loading failed: {body.get('error')}; see `docker compose logs api`")
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(1)
    raise SystemExit(f"/health was not 200 after {timeout_s} s")


def cache_size_gb() -> float:
    out = compose("exec", "-T", "api", "du", "-sb", "/data/hf")
    return round(int(out.split()[0]) / 2**30, 2)


def start(kind: str, base: str, timeout_s: float) -> dict:
    wall = time.time()
    began = time.monotonic()
    if kind == "cold":
        compose("up", "-d", "--no-build", "api")
    else:
        compose("restart", "api")
    seconds = wait_healthy(base, began, timeout_s)
    return {"start": kind, "seconds_to_healthy": seconds, "models_loaded_seconds": models_loaded_seconds(wall - 1),
            "hf_cache_gb": cache_size_gb()}


def resume_cold(base: str, timeout_s: float) -> dict:
    """A cold start already running (e.g. a slow first download outlasted --timeout): time it from the
    container's own start time, so the number is the same as if this script had started it."""
    container = compose("ps", "-q", "api").strip()
    started = json.loads(subprocess.run(["docker", "inspect", container], check=True, capture_output=True,
                                        text=True).stdout)[0]["State"]["StartedAt"]
    started_at = datetime.fromisoformat(started[:26].rstrip("Z") + "+00:00").timestamp()
    wait_healthy(base, time.monotonic(), timeout_s)
    return {"start": "cold", "seconds_to_healthy": round(time.time() - started_at, 1), "resumed": True,
            "models_loaded_seconds": models_loaded_seconds(started_at - 1), "hf_cache_gb": cache_size_gb()}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true",
                        help="the cold start is already running: wait for it instead of starting a new one")
    args = parser.parse_args(argv)

    if args.resume:
        cold = resume_cold(args.base, args.timeout)
    else:
        compose("rm", "-sf", "api")
        project = json.loads(compose("config", "--format", "json"))["name"]
        subprocess.run(["docker", "volume", "rm", f"{project}_hf-cache"], capture_output=True)   # cold: empty cache
        compose("up", "-d", "--wait", "redis")
        cold = start("cold", args.base, args.timeout)
    runs = [cold, start("warm", args.base, args.timeout)]
    status, result = get(f"{args.base}/verify", {"text": CLAIM}, timeout=120)
    _, version = get(f"{args.base}/version")
    report = {
        "runs": runs,
        "verify": {"status": status, "verdict": result.get("verdict"), "latency_ms": result.get("latency_ms"),
                   "backend": f"{result.get('model', {}).get('verifier_backend')}/"
                              f"{result.get('model', {}).get('reranker_backend')}"},
        "version": {"git_sha": version.get("git_sha"), "verifier_sha256": version.get("model", {}).get("verifier_sha256"),
                    "corpus_passages": version.get("model", {}).get("corpus_passages")},
        "note": "Download speed depends on the network; the warm start is the number that repeats.",
    }
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
