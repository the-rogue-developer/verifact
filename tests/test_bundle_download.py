"""The server downloads only the bundle files its config serves (offline: a fake snapshot_download).

The patterns go through huggingface_hub's own filter, so this checks what the Hub client
would really fetch from the bundle repo, not just the pattern strings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from huggingface_hub.utils import filter_repo_objects

from verifact.serving.loader import bundle_patterns, bundle_root, load_serving_config

ROOT = Path(__file__).resolve().parents[1]
REVISION = "c6f0a586962c90632b8580bf1a71a1d69b116841"

# The files of the uploaded bundle (scripts/model_bundle.py output).
BUNDLE = [
    "BUNDLE_MANIFEST.json",
    "data/corpus/passages.jsonl",
    "artifacts/index/bm25.pkl",
    "artifacts/index/dense.faiss",
    *[f"artifacts/nli_factcheck/best/{name}" for name in (
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "training_args.bin",
        "verifact_run.json", "verifact_task.json")],
    *[f"artifacts/onnx/reranker/{name}" for name in (
        "config.json", "export_manifest.json", "model.int8.onnx", "model.onnx", "tokenizer.json",
        "tokenizer_config.json")],
    *[f"artifacts/onnx/verifier/{name}" for name in (
        "config.json", "export_manifest.json", "model.int8.onnx", "model.onnx", "tokenizer.json",
        "tokenizer_config.json", "verifact_task.json")],
]
ONNX_FILES = {"fp32": {"name": "model.onnx"}, "int8": {"name": "model.int8.onnx"}}


class FakeHub:
    """snapshot_download over BUNDLE: records what each call would fetch, writes the manifests it fetched."""

    def __init__(self, snapshot: Path):
        self.snapshot, self.calls = snapshot, []

    def __call__(self, *, repo_id, revision, repo_type, cache_dir, allow_patterns=None, ignore_patterns=None):
        assert (repo_id, revision, repo_type) == ("someone/verifact-models", REVISION, "model")
        fetched = list(filter_repo_objects(BUNDLE, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns))
        self.calls.append(fetched)
        for name in fetched:
            if name.endswith("export_manifest.json"):
                path = self.snapshot / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"files": ONNX_FILES}), encoding="utf-8")
        return str(self.snapshot)

    @property
    def fetched(self) -> set[str]:
        return {name for call in self.calls for name in call}


@pytest.fixture
def cfg():
    cfg = load_serving_config(ROOT / "configs" / "serving.yaml")
    cfg["serving"]["bundle"] = {"repo_id": "someone/verifact-models", "revision": REVISION}
    return cfg


def download(cfg: dict, tmp_path: Path, **serving) -> set[str]:
    cfg["serving"].update(serving)
    hub = FakeHub(tmp_path)
    assert bundle_root(cfg["serving"], cfg["pipeline"], download=hub) == tmp_path
    return hub.fetched


def test_the_served_config_skips_int8_files_and_the_onnx_reranker(cfg, tmp_path):
    # configs/serving.yaml: verifier ONNX fp32, re-ranker on PyTorch (public Hub model, not in the bundle).
    fetched = download(cfg, tmp_path)
    assert "artifacts/onnx/verifier/model.onnx" in fetched
    assert not any(name.endswith(".int8.onnx") for name in fetched)
    assert not any(name.startswith("artifacts/onnx/reranker/") for name in fetched)
    # auto backend: the PyTorch verifier is the fallback, so it comes too; corpus and index always do.
    assert {"artifacts/nli_factcheck/best/model.safetensors", "data/corpus/passages.jsonl",
            "artifacts/index/bm25.pkl", "artifacts/index/dense.faiss", "BUNDLE_MANIFEST.json"} <= fetched


def test_onnx_only_backend_skips_the_pytorch_verifier(cfg, tmp_path):
    fetched = download(cfg, tmp_path, backend="onnx")
    assert not any(name.startswith("artifacts/nli_factcheck/") for name in fetched)
    assert "artifacts/onnx/verifier/model.onnx" in fetched


def test_int8_variant_fetches_the_file_its_manifest_names(cfg, tmp_path):
    cfg["serving"]["onnx"] = {"verifier": {"dir": "artifacts/onnx/verifier", "variant": "int8"},
                              "reranker": {"dir": "artifacts/onnx/reranker", "variant": "int8"}}
    fetched = download(cfg, tmp_path)
    onnx = {name for name in fetched if name.endswith(".onnx")}
    assert onnx == {"artifacts/onnx/verifier/model.int8.onnx", "artifacts/onnx/reranker/model.int8.onnx"}
    assert "artifacts/onnx/reranker/tokenizer.json" in fetched


def test_pytorch_backend_fetches_no_onnx_folder(cfg, tmp_path):
    fetched = download(cfg, tmp_path, backend="pytorch")
    assert not any(name.startswith("artifacts/onnx/") for name in fetched)
    assert "artifacts/nli_factcheck/best/training_args.bin" in fetched   # part of the verifier fingerprint


def test_no_bundle_means_local_paths_and_no_download(cfg):
    cfg["serving"]["bundle"] = {"repo_id": None, "revision": None}

    def no_download(**_):
        raise AssertionError("must not download")

    assert bundle_root(cfg["serving"], cfg["pipeline"], download=no_download) == Path(".")


def test_patterns_ignore_absolute_paths_and_leading_dot(cfg):
    cfg["pipeline"]["retrieval"]["corpus"] = "./data/corpus/passages.jsonl"
    cfg["pipeline"]["retrieval"]["index_dir"] = str(ROOT / "artifacts" / "index")   # outside the bundle
    allow, _ = bundle_patterns(cfg["serving"], cfg["pipeline"])
    assert "data/corpus/passages.jsonl" in allow
    assert not any("index" in pattern for pattern in allow)
