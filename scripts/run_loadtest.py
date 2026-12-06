"""Run the M1 latency measurement: each backend x cache mode x user count.

    python scripts/run_loadtest.py --label laptop

For every backend (onnx, pytorch) and cache mode (uncached, cached) it starts
uvicorn on a local port with that setting, waits for /health, runs Locust
headless at each user count and reads its stats. A throwaway API key with a high
limit is generated per run (only its hash reaches the server), so the rate limiter
stays in the measured path without blocking the test.

Writes results/serving/loadtest_<label>.json and prints the latency table. The
server logs go to artifacts/loadtest/ and are checked to contain none of the
messages (the logging privacy rule, on the real server).

Against a deployed server (M3), which keeps its own settings and cache:

    VERIFACT_LOADTEST_KEY=<key> python scripts/run_loadtest.py --url https://<domain> --label azure

  * The key is read from an environment variable, never the command line (shell history, process
    list); the server must have its hash in VERIFACT_API_KEY_HASHES.
  * Uncached: the messages are split into one disjoint slice per user count, and each message is
    sent once, so every request is a cache miss. Empty the server's cache first
    (deploy.sh flush-cache): a hit in this phase is counted as a failure.
  * Cached: the messages already sent, at --cached-rate requests per second per user, so the test
    stays inside the trusted-client rate limit. --cached-only skips the uncached phase: it first sends
    every message once, one at a time (so all are cached), then runs only this phase.
  * Both the client time (Locust, through the internet, Caddy and TLS) and the server's own time
    (latency_ms in each response) are reported.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.api.limits import hash_key  # noqa: E402
from verifact.serving.loader import cpu_count  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wait_healthy(url: str, process: subprocess.Popen, timeout: float = 600) -> float:
    began = time.perf_counter()
    while time.perf_counter() - began < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as response:
                if response.status == 200:
                    return time.perf_counter() - began
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(2)
    raise TimeoutError("server did not become healthy")


def post(url: str, text: str, key: str) -> dict:
    request = urllib.request.Request(url + "/verify", data=json.dumps({"text": text}).encode("utf-8"),
                                     headers={"content-type": "application/json", "X-API-Key": key})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def locust_stats(prefix: Path) -> dict:
    with open(f"{prefix}_stats.csv", encoding="utf-8") as handle:
        row = next(r for r in csv.DictReader(handle) if r["Name"] == "/verify")
    return {"requests": int(row["Request Count"]), "failures": int(row["Failure Count"]),
            "p50_ms": float(row["50%"]), "p95_ms": float(row["95%"]), "p99_ms": float(row["99%"]),
            "mean_ms": round(float(row["Average Response Time"]), 1), "rps": round(float(row["Requests/s"]), 2)}


def message_slices(messages: list[str], parts: int) -> list[list[str]]:
    """Split the messages into `parts` disjoint slices of near-equal size, in order (none for 0 parts)."""
    if parts <= 0:
        return []
    size, extra = divmod(len(messages), parts)
    slices, start = [], 0
    for index in range(parts):
        end = start + size + (1 if index < extra else 0)
        slices.append(messages[start:end])
        start = end
    return slices


def percentiles(values: list[float]) -> dict:
    """p50 / p95 / max of the server's own latency_ms values (nearest rank)."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return {"server_p50_ms": None, "server_p95_ms": None, "server_max_ms": None}

    def rank(q: float) -> float:
        return ordered[max(0, min(len(ordered) - 1, round(q * len(ordered)) - 1))]

    return {"server_p50_ms": rank(0.50), "server_p95_ms": rank(0.95), "server_max_ms": ordered[-1]}


def warm_cache(messages: list[str], send, attempts: int = 3, wait_s: float = 10.0) -> dict:
    """Send each message once, one at a time, so every message is cached before a cached-only run.

    `send(text)` returns the response body; it raises urllib.error.HTTPError on 429/503 (the server is
    busy with other users) and is retried after `wait_s`. One request at a time keeps the shared
    server's queue free for real users."""
    import urllib.error

    counts = {"sent": 0, "hits": 0, "misses": 0, "errors": 0}
    for text in messages:
        for attempt in range(attempts):
            try:
                body = send(text)
            except urllib.error.HTTPError as error:
                if error.code in (429, 503) and attempt < attempts - 1:
                    time.sleep(wait_s)
                    continue
                counts["errors"] += 1
                break
            counts["sent"] += 1
            counts["hits" if body.get("cached") else "misses"] += 1
            break
    return counts


def run_locust(url: str, users: int, seconds: int, prefix: Path, env: dict) -> dict:
    subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"), "--headless",
                    "-u", str(users), "-r", str(users), "-t", f"{seconds}s", "--host", url, "--csv", str(prefix),
                    "--only-summary", "--loglevel", "WARNING"],
                   env={**os.environ, **env}, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return locust_stats(prefix)


def remote(args: argparse.Namespace, messages: list[str]) -> dict:
    """Measure a deployed server (see the module docstring)."""
    key = os.environ.get(args.api_key_env)
    if not key:
        raise SystemExit(f"set {args.api_key_env} to an API key whose hash the server has")
    url = args.url.rstrip("/")
    logs = ROOT / "artifacts" / "loadtest"
    logs.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url + "/version", timeout=10) as response:
        version = json.loads(response.read())
    model = version["model"]
    results = {"label": args.label, "mode": "remote", "host": urlparse(url).hostname,
               "git_sha": version.get("git_sha"), "messages": len(messages),
               "server": {key_: model.get(key_) for key_ in ("verifier_backend", "reranker_backend",
                                                             "threads_per_request", "max_concurrent_inference")},
               "runs": []}
    users_list = [] if args.cached_only else (args.users or [1, 2, 3])
    sent: list[str] = []
    if args.cached_only:
        # Re-measure only the cached phase, e.g. when an uncached run left some messages uncached.
        results["warm"] = warm_cache(messages, lambda text: post(url, text, key))
        print(json.dumps({"warm": results["warm"]}), flush=True)
        sent = list(messages)
    for users, chunk in zip(users_list, message_slices(messages, len(users_list))):
        chunk_file, times_file = logs / f"remote_{args.label}_uncached_{users}.json", logs / f"times_{users}.json"
        chunk_file.write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
        times_file.unlink(missing_ok=True)
        stats = run_locust(url, users, 120 * len(chunk), logs / f"locust_{args.label}_remote_uncached_{users}",
                           {"LOADTEST_MODE": "uncached", "LOADTEST_API_KEY": key, "LOADTEST_ONCE": "1",
                            "LOADTEST_MESSAGES": str(chunk_file), "LOADTEST_SERVER_TIMES": str(times_file)})
        server = percentiles(json.loads(times_file.read_text(encoding="utf-8")) if times_file.exists() else [])
        run = {"mode": "uncached", "users": users, "sent": len(chunk), **stats, **server}
        results["runs"].append(run)
        print(json.dumps(run), flush=True)
        if stats["failures"]:
            print(f"warning: {stats['failures']} failed requests (503 busy, 429 limited, or cache hits: "
                  "run deploy.sh flush-cache before an uncached run)", flush=True)
        sent += chunk
    cached_file = logs / f"remote_{args.label}_cached.json"
    cached_file.write_text(json.dumps(sent, ensure_ascii=False), encoding="utf-8")
    for users in args.cached_users:
        times_file = logs / f"times_cached_{users}.json"
        times_file.unlink(missing_ok=True)
        stats = run_locust(url, users, args.cached_seconds, logs / f"locust_{args.label}_remote_cached_{users}",
                           {"LOADTEST_MODE": "cached", "LOADTEST_API_KEY": key, "LOADTEST_MESSAGES": str(cached_file),
                            "LOADTEST_RATE": str(args.cached_rate), "LOADTEST_SERVER_TIMES": str(times_file)})
        server = percentiles(json.loads(times_file.read_text(encoding="utf-8")) if times_file.exists() else [])
        run = {"mode": "cached", "users": users, "rate_per_user": args.cached_rate, "seconds": args.cached_seconds,
               **stats, **server}
        results["runs"].append(run)
        print(json.dumps(run), flush=True)
    return results


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="laptop")
    parser.add_argument("--backends", nargs="*", default=["onnx", "pytorch"])
    parser.add_argument("--users", nargs="*", type=int, default=None,
                        help="user counts (default: 2 4 8 locally; 1 2 3 with --url)")
    parser.add_argument("--uncached-seconds", type=int, default=90)
    parser.add_argument("--cached-seconds", type=int, default=30)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--messages", default=str(ROOT / "loadtest" / "messages.json"))
    parser.add_argument("--url", help="measure this deployed server instead of starting one")
    parser.add_argument("--api-key-env", default="VERIFACT_LOADTEST_KEY",
                        help="environment variable holding the API key (--url)")
    parser.add_argument("--cached-users", nargs="*", type=int, default=[2, 4], help="(--url)")
    parser.add_argument("--cached-rate", type=float, default=1.0, help="requests/s per user, cached phase (--url)")
    parser.add_argument("--cached-only", action="store_true",
                        help="(--url) skip the uncached phase: send every message once, one at a time, so all "
                             "are cached, then run only the cached phase")
    args = parser.parse_args(argv)
    if args.url:
        messages = json.loads(Path(args.messages).read_text(encoding="utf-8"))
        results = remote(args, messages)
        out = ROOT / "results" / "serving" / f"loadtest_{args.label}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        return results
    args.users = args.users or [2, 4, 8]

    url = f"http://127.0.0.1:{args.port}"
    messages = json.loads(Path(args.messages).read_text(encoding="utf-8"))
    logs = ROOT / "artifacts" / "loadtest"
    logs.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(24)
    results = {"label": args.label, "cpus": cpu_count(), "messages": len(messages), "runs": []}
    for backend in args.backends:
        for mode in ("uncached", "cached"):
            overrides = [f"serving.backend={backend}", f"cache.enabled={'false' if mode == 'uncached' else 'true'}",
                         "api.rate_limits.api_key=[1000000/minute]"]
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "VERIFACT_SET": ";".join(overrides),
                   "VERIFACT_API_KEY_HASHES": hash_key(key)}
            env.pop("REDIS_URL", None)        # the in-process cache; a laptop has no Redis
            log_path = logs / f"server_{backend}_{mode}.log"
            with open(log_path, "w", encoding="utf-8") as log:
                server = subprocess.Popen([sys.executable, "-m", "uvicorn", "verifact.api.app:app", "--port",
                                           str(args.port), "--no-access-log"], cwd=ROOT, env=env, stdout=log,
                                          stderr=subprocess.STDOUT)
            try:
                startup = wait_healthy(url, server)
                with urllib.request.urlopen(url + "/version") as response:
                    model = json.loads(response.read())["model"]
                if mode == "cached":
                    for text in messages:
                        post(url, text, key)
                else:
                    post(url, messages[0], key)     # one warm-up request (first-call allocations)
                for users in args.users:
                    seconds = args.uncached_seconds if mode == "uncached" else args.cached_seconds
                    prefix = logs / f"locust_{args.label}_{backend}_{mode}_{users}"
                    subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"),
                                    "--headless", "-u", str(users), "-r", str(users), "-t", f"{seconds}s",
                                    "--host", url, "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING"],
                                   env={**os.environ, "LOADTEST_MODE": mode, "LOADTEST_API_KEY": key,
                                        "LOADTEST_MESSAGES": args.messages}, check=False,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    run = {"backend": backend, "verifier": model["verifier_backend"],
                           "reranker": model["reranker_backend"], "threads": model["threads_per_request"],
                           "workers": model["max_concurrent_inference"], "mode": mode, "users": users,
                           "seconds": seconds, "startup_s": round(startup, 1), **locust_stats(prefix)}
                    results["runs"].append(run)
                    print(json.dumps(run), flush=True)
            finally:
                server.terminate()
                server.wait(30)
            text = log_path.read_text(encoding="utf-8")
            leaked = sum(message in text for message in messages)
            results.setdefault("log_privacy", {})[f"{backend}_{mode}"] = {"log_lines": text.count("\n"),
                                                                         "messages_found_in_log": leaked}
    out = ROOT / "results" / "serving" / f"loadtest_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
