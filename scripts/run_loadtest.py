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


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="laptop")
    parser.add_argument("--backends", nargs="*", default=["onnx", "pytorch"])
    parser.add_argument("--users", nargs="*", type=int, default=[2, 4, 8])
    parser.add_argument("--uncached-seconds", type=int, default=90)
    parser.add_argument("--cached-seconds", type=int, default=30)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--messages", default=str(ROOT / "loadtest" / "messages.json"))
    args = parser.parse_args(argv)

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
