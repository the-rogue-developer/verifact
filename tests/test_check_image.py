"""scripts/check_image.py: the secret and file rules (offline; the docker calls are not run here)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_image  # noqa: E402

# Built at run time, so this file holds no token-shaped string for a scanner to flag.
FAKE_HF = "hf_" + "Ab3" * 12
FAKE_GITHUB = "ghp_" + "x9Z" * 13


def test_secret_values_from_the_environment_and_env_file_are_both_checked(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN='from-the-env-file-123'\nPOSTGRES_PASSWORD=pw-from-file-456\n"
                        "VERIFACT_SET=serving.threads=2\nSHORT=abc\n", encoding="utf-8")
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw-from-environment-789")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    values = check_image.secret_values(["HF_TOKEN", "POSTGRES_PASSWORD", "SHORT"], env_file)
    assert values == {"HF_TOKEN (.env)": b"from-the-env-file-123", "POSTGRES_PASSWORD (.env)": b"pw-from-file-456",
                      "POSTGRES_PASSWORD (environment)": b"pw-from-environment-789"}


def test_scan_finds_exact_secret_values_and_token_shapes_but_never_reports_the_value():
    secrets = {"HF_TOKEN (.env)": b"my-real-token-value"}
    data = f"x = '{FAKE_HF}'\ny = '{FAKE_GITHUB}'\nz = 'my-real-token-value'\n".encode()
    findings = check_image.scan_bytes(data, "/app/x.py", secrets, regex=True)
    assert {f["kind"] for f in findings} == {"secret_value:HF_TOKEN (.env)", "huggingface_token", "github_token"}
    assert all("my-real-token-value" not in str(f) for f in findings)
    # Large files get only the exact-value search.
    assert [f["kind"] for f in check_image.scan_bytes(data, "/big.so", secrets, regex=False)] == \
        ["secret_value:HF_TOKEN (.env)"]


def test_clean_text_has_no_findings():
    data = b"hf_hub_download('intfloat/multilingual-e5-base')  # hf_ prefixes in library code are fine"
    assert check_image.scan_bytes(data, "/lib.py", {}, regex=True) == []


def test_published_library_tokens_are_allowed_only_where_they_are_published():
    data = f"TOKEN = '{FAKE_HF}'".encode()
    lib = "/opt/venv/lib/python3.12/site-packages/transformers/testing_utils.py"
    assert check_image.scan_bytes(data, lib, {}, regex=True) == []
    assert check_image.scan_bytes(data, "/opt/venv/lib/python3.12/site-packages/transformers/x.py", {}, True)
    assert check_image.scan_bytes(data, "/app/configs/serving.yaml", {}, regex=True)


def test_file_rules():
    forbidden = check_image.forbidden_file
    site = "/opt/venv/lib/python3.12/site-packages"
    for name in ("/app/.env", "/app/.env.local", "/src/.git", "/data/hf/token", "/root/.ssh/id_rsa",
                 "/app/artifacts/onnx/verifier/model.onnx", "/app/model.safetensors", "/app/data/corpus/passages.jsonl"):
        assert forbidden(name), name
    for name in ("/app/.env.example", "/usr/lib/python3.12/token.py", "/app/configs/serving.yaml",
                 f"{site}/pkg/tests/data/sample.jsonl", f"{site}/onnxruntime/datasets/sigmoid.onnx",
                 f"{site}/pip/_vendor/certifi/cacert.pem", "/usr/local/lib/python3.12/site-packages/x/cacert.pem"):
        assert not forbidden(name), name
    for name in (f"{site}/pkg/.env", f"{site}/pkg/token", f"{site}/pkg/.git"):   # names apply everywhere
        assert forbidden(name), name
