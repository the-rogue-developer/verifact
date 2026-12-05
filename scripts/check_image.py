"""Check a built API image: its size, and that no secret or model/data file is inside it.

    python scripts/check_image.py verifact-api:local --out results/serving/image_check.json
    python scripts/check_image.py verifact-api:local --container verifact-api-1   # also a running container

What is checked (the run fails on any finding):
  * every file in the image filesystem (docker export) for
      - the exact values of the secrets named by --secret-env (default: HF_TOKEN, POSTGRES_PASSWORD), read
        from the environment and from .env; they are never printed, only "found in <file>";
      - token-shaped strings (Hugging Face, GitHub, AWS, private keys), in files under 10 MB;
      - file names that must not ship: .env, .git, keys, model weights, datasets;
  * the image config (environment, labels) and every layer's build command (docker history);
  * with --container: that container's environment, so a token passed as a variable is caught.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

TOKEN_PATTERNS = {
    "huggingface_token": re.compile(rb"\bhf_[A-Za-z0-9]{34,}\b"),
    "github_token": re.compile(rb"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{60,}\b"),
    "aws_access_key": re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
}
# A file name that must never be in the image, wherever it is.
FORBIDDEN_NAMES = re.compile(r"(^|/)(\.env(\..+)?|\.git|id_rsa|id_ed25519|\.netrc|\.pypirc|token)$")
FORBIDDEN_SUFFIXES = (".pem", ".key", ".safetensors", ".onnx", ".faiss", ".pkl", ".joblib", ".jsonl", ".parquet")
# Allowed despite the rules above: .env.example is a template, and library test fixtures inside site-packages
# (a real secret would not live there; exact secret values are still searched in every file).
ALLOWED = re.compile(r"(^|/)\.env\.example$|/site-packages/.+/(tests?|testing)/")
# Installed libraries ship sample models (onnxruntime/datasets/*.onnx) and the public CA bundle (certifi's
# cacert.pem): the suffix rules are for our own files. The name rules, the private-key pattern and the
# exact secret values still apply to library files.
LIBRARY = re.compile(r"/site-packages/|^/usr/(local/)?lib/python3")
# Token-shaped strings that libraries publish on purpose. transformers' testing_utils.py holds a token for
# Hugging Face's sandboxed CI Hub ("Not critical, only usable on the sandboxed CI instance").
PUBLIC_TOKENS = {"huggingface_token": re.compile(r"/site-packages/transformers/(__pycache__/)?testing_utils\.(py|cpython-\d+\.pyc)$")}
REGEX_MAX_BYTES = 10 * 2**20


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout


def secret_values(names: list[str], env_file: Path) -> dict[str, bytes]:
    """label -> value for every secret set in the environment AND in .env (empty ones are skipped).

    Both are checked: they can differ (a write token in the shell, the read-only server token in .env),
    and either one leaking into the image is a finding."""
    values = {f"{name} (environment)": os.environ.get(name, "") for name in names}
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key in names:
                values[f"{key} (.env)"] = value.strip().strip('"').strip("'")
    # Very short values would match by chance; a real token or password is longer.
    return {label: value.encode() for label, value in values.items() if len(value) >= 8}


def scan_bytes(data: bytes, where: str, secrets: dict[str, bytes], regex: bool) -> list[dict]:
    findings = [{"kind": f"secret_value:{name}", "where": where} for name, value in secrets.items() if value in data]
    if regex:
        findings += [{"kind": kind, "where": where} for kind, pattern in TOKEN_PATTERNS.items()
                     if pattern.search(data) and not (kind in PUBLIC_TOKENS and PUBLIC_TOKENS[kind].search(where))]
    return findings


def forbidden_file(name: str, is_file: bool = True) -> bool:
    if ALLOWED.search(name):
        return False
    return bool(FORBIDDEN_NAMES.search(name)) or (
        is_file and name.endswith(FORBIDDEN_SUFFIXES) and not LIBRARY.search(name))


def scan_filesystem(image: str, secrets: dict[str, bytes]) -> tuple[list[dict], int]:
    container = docker("create", image).strip()
    findings, files = [], 0
    try:
        export = subprocess.Popen(["docker", "export", container], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=export.stdout, mode="r|") as tar:
            for member in tar:
                name = "/" + member.name.lstrip("./")
                if forbidden_file(name, member.isfile()):
                    findings.append({"kind": "forbidden_file", "where": name})
                if not member.isfile():
                    continue
                files += 1
                data = tar.extractfile(member).read()
                regex = member.size <= REGEX_MAX_BYTES and not ALLOWED.search(name)
                findings += scan_bytes(data, name, secrets, regex)
        if export.wait() != 0:
            raise RuntimeError("docker export failed")
    finally:
        docker("rm", container)
    return findings, files


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--container", help="also check this running container's environment")
    parser.add_argument("--secret-env", nargs="*", default=["HF_TOKEN", "POSTGRES_PASSWORD"])
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    secrets = secret_values(args.secret_env, Path(args.env_file))
    info = json.loads(docker("image", "inspect", args.image))[0]
    config = info["Config"]
    history = docker("history", "--no-trunc", "--format", "{{.CreatedBy}}", args.image)
    findings = scan_bytes(json.dumps(config).encode(), "image config", secrets, True)
    findings += scan_bytes(history.encode(), "layer history", secrets, True)
    fs_findings, files = scan_filesystem(args.image, secrets)
    findings += fs_findings
    if args.container:
        env = json.loads(docker("inspect", args.container))[0]["Config"]["Env"]
        findings += scan_bytes("\n".join(env).encode(), f"container {args.container} environment", secrets, True)
        findings += [{"kind": "secret_in_environment", "where": item.split("=", 1)[0]} for item in env
                     if item.split("=", 1)[0] in args.secret_env and item.split("=", 1)[1]]

    report = {
        "image": args.image,
        "id": info["Id"],
        "platform": f"{info['Os']}/{info['Architecture']}",
        "size_bytes": info["Size"],
        "size_gb": round(info["Size"] / 2**30, 2),
        "layers": len(info["RootFS"]["Layers"]),
        "user": config.get("User") or "root",
        "files_scanned": files,
        "secret_values_checked": sorted(secrets),   # names only
        "container_checked": args.container,
        "findings": findings,
        "passed": not findings and (config.get("User") or "root") != "root",
    }
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if not report["passed"]:
        sys.exit(1)
    return report


if __name__ == "__main__":
    main()
