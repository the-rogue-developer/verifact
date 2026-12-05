"""Load everything the API serves: config checks, models, corpus, backend choice.

Split in two on purpose:
  * ``check_serving_config`` is cheap (config only) and runs before the server
    accepts requests: a misconfigured server never starts.
  * ``load_serving`` is slow (downloads, model loading) and runs in a background
    thread, so /health can answer 503 "loading" meanwhile.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from ..config import load_config
from .export import model_fingerprint

log = logging.getLogger("verifact.serving")


class ServingConfigError(ValueError):
    """The serving config would break a deployment rule; the server must not start."""


@dataclass
class Loaded:
    pipeline: object
    info: dict = field(default_factory=dict)   # what /version reports


def load_serving_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = load_config(path, overrides)
    cfg["pipeline"] = load_config(cfg["serving"]["pipeline_config"])
    return cfg


def check_serving_config(cfg: dict) -> None:
    serving, retrieval = cfg["serving"], cfg["pipeline"]["retrieval"]
    if serving.get("require_relevance_floor", True):
        if retrieval.get("min_rerank_score") is None or not retrieval.get("use_reranker"):
            raise ServingConfigError("serving.require_relevance_floor is on, but retrieval.min_rerank_score is null "
                                     "or the re-ranker is off: the API must not give verdicts on irrelevant evidence")
    if serving.get("backend", "auto") not in {"auto", "onnx", "pytorch"}:
        raise ServingConfigError(f"serving.backend must be auto, onnx or pytorch, not {serving['backend']!r}")
    bundle = serving.get("bundle") or {}
    if bundle.get("repo_id") and not _is_commit(bundle.get("revision")):
        raise ServingConfigError("serving.bundle.revision must be a full 40-character commit hash, so a deployment "
                                 "always serves the same files")


def check_corpus_sources(passages: list[dict], allowed: list[str]) -> None:
    found = {p.get("source") for p in passages}
    if found - set(allowed):
        raise ServingConfigError(f"the corpus holds sources {sorted(map(str, found - set(allowed)))} outside "
                                 f"serving.allowed_sources {allowed}; refusing to serve them")


def _is_commit(revision) -> bool:
    return isinstance(revision, str) and len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)


def cpu_count() -> int:
    """CPUs this process may run on (affinity-aware on Linux)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def inference_threads(serving: dict) -> int:
    if serving.get("threads"):
        return int(serving["threads"])
    return max(1, cpu_count() // max(1, int(serving["max_concurrent_inference"])))


def _bundle_path(path: str | None) -> str | None:
    """A config path as it appears inside the bundle repo; None for an absolute path (not in the bundle)."""
    if not path or Path(path).is_absolute():
        return None
    return Path(path).as_posix().removeprefix("./").rstrip("/")


def _served_onnx(serving: dict) -> list[str]:
    """The models served from an ONNX file: none on the pytorch backend, or for a model whose variant is pytorch."""
    if serving.get("backend", "auto") == "pytorch":
        return []
    return [kind for kind in ("verifier", "reranker") if serving["onnx"][kind]["variant"] != "pytorch"]


def bundle_patterns(serving: dict, pipeline: dict) -> tuple[list[str], list[str]]:
    """(allow, ignore) patterns for the files this config serves, without the ONNX model files.

    The bundle holds every option (the PyTorch verifier, fp32 and int8 ONNX files for both models),
    about 2.7 GB, but a server uses only some of them. Downloading only those makes the first
    start faster and the cache volume smaller. The PyTorch verifier is kept on the auto backend:
    it is the fallback when an ONNX file fails to load."""
    retrieval = pipeline["retrieval"]
    folders = [retrieval.get("index_dir", "artifacts/index")]
    if serving.get("backend", "auto") != "onnx" or "verifier" not in _served_onnx(serving):
        folders.append(pipeline["verifier"]["model_dir"])
    onnx_dirs = [serving["onnx"][kind]["dir"] for kind in _served_onnx(serving)]
    allow = ["BUNDLE_MANIFEST.json"]
    allow += [p for p in [_bundle_path(retrieval["corpus"])] if p]
    allow += [f"{p}/*" for p in map(_bundle_path, folders + onnx_dirs) if p]
    # An ONNX folder's tokenizer and manifest yes, its model files not yet: the manifest names the one to fetch.
    ignore = [f"{p}/*.onnx" for p in map(_bundle_path, onnx_dirs) if p]
    return allow, ignore


def onnx_model_patterns(serving: dict, root: Path) -> list[str]:
    """The one ONNX file per served model, as named by its export manifest (fp32: model.onnx, int8: ...)."""
    from .export import read_manifest

    patterns = []
    for kind in _served_onnx(serving):
        folder, variant = _bundle_path(serving["onnx"][kind]["dir"]), serving["onnx"][kind]["variant"]
        if folder is None:
            continue
        files = read_manifest(root / folder).get("files", {})
        if variant in files:   # a missing variant is reported by the loader, with the variants that exist
            patterns.append(f"{folder}/{files[variant]['name']}")
    return patterns


def bundle_root(serving: dict, pipeline: dict, download=None) -> Path:
    """Local folder that relative paths resolve against: the repo, or the Hub snapshot.

    download defaults to huggingface_hub.snapshot_download; tests pass a fake one."""
    bundle = serving.get("bundle") or {}
    if not bundle.get("repo_id"):
        return Path(".")
    if download is None:
        from huggingface_hub import snapshot_download as download

    # The token is read from HF_TOKEN by huggingface_hub itself; it is never passed around or logged.
    options = {"repo_id": bundle["repo_id"], "revision": bundle["revision"], "repo_type": "model",
               "cache_dir": serving.get("model_cache_dir")}
    allow, ignore = bundle_patterns(serving, pipeline)
    root = Path(download(allow_patterns=allow, ignore_patterns=ignore, **options))
    # Second step: the ONNX file each manifest names. Files already in the cache are not downloaded again.
    models = onnx_model_patterns(serving, root)
    if models:
        root = Path(download(allow_patterns=models, **options))
    return root


def _under(root: Path, path: str | None) -> str | None:
    if path is None or Path(path).is_absolute():
        return path
    return str(root / path)


def config_hash(cfg: dict) -> str:
    """Hash of everything that changes a verdict: the pipeline config and the backend choice."""
    relevant = {"pipeline": cfg["pipeline"], "backend": cfg["serving"].get("backend"),
                "onnx": cfg["serving"].get("onnx")}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()


def _onnx_models(serving: dict, pipeline_cfg: dict, root: Path, threads: int):
    """The ONNX verifier and re-ranker; None for a model whose variant is "pytorch".

    Why a model may stay on PyTorch: check_onnx_parity.py chooses per model, and the
    cross-encoder's ONNX graph was slower than PyTorch on 50 pairs of up to 512 tokens."""
    from .onnx_backend import OnnxCrossEncoder, OnnxVerifier

    pool = int(serving["max_concurrent_inference"])
    onnx = serving["onnx"]
    verifier = reranker = None
    if onnx["verifier"]["variant"] != "pytorch":
        verifier = OnnxVerifier(_under(root, onnx["verifier"]["dir"]), onnx["verifier"]["variant"], threads=threads,
                                pool_size=pool, expected_fingerprint=pipeline_cfg["verifier"].get("sha256"))
    if onnx["reranker"]["variant"] != "pytorch":
        retrieval = pipeline_cfg["retrieval"]
        reranker = OnnxCrossEncoder(_under(root, onnx["reranker"]["dir"]), onnx["reranker"]["variant"],
                                    threads=threads, pool_size=pool, max_length=retrieval.get("reranker_max_length"))
        if (reranker.manifest["source"], reranker.manifest["revision"]) != (retrieval["reranker_model"],
                                                                             retrieval.get("reranker_revision")):
            raise ServingConfigError("the ONNX re-ranker was exported from a different model or revision than "
                                     "retrieval.reranker_model / reranker_revision")
    return verifier, reranker


def load_serving(cfg: dict) -> Loaded:
    import torch

    from ..pipeline.build import build_pipeline
    from ..retrieval.corpus import load_corpus

    serving = cfg["serving"]
    pipeline_cfg = copy.deepcopy(cfg["pipeline"])
    root = bundle_root(serving, pipeline_cfg)
    retrieval = pipeline_cfg["retrieval"]
    retrieval["corpus"] = _under(root, retrieval["corpus"])
    retrieval["index_dir"] = _under(root, retrieval.get("index_dir", "artifacts/index"))
    pipeline_cfg["verifier"]["model_dir"] = _under(root, pipeline_cfg["verifier"]["model_dir"])

    threads = inference_threads(serving)
    torch.set_num_threads(threads)    # the dense encoder (and the PyTorch fallback) run in PyTorch

    passages = load_corpus(retrieval["corpus"])
    check_corpus_sources(passages, serving["allowed_sources"])

    backend, verifier, reranker = serving.get("backend", "auto"), None, None
    if backend in {"onnx", "auto"}:
        try:
            verifier, reranker = _onnx_models(serving, pipeline_cfg, root, threads)
        except ServingConfigError:
            raise
        except Exception as error:  # noqa: BLE001 - "auto" falls back to PyTorch, "onnx" does not
            if backend == "onnx":
                raise
            log.warning("onnx_unavailable", extra={"fields": {"error": type(error).__name__,
                                                              "fallback": "pytorch"}})
    expected = pipeline_cfg["verifier"].get("sha256")
    if verifier is None and expected and model_fingerprint(pipeline_cfg["verifier"]["model_dir"]) != expected:
        raise ServingConfigError("the verifier folder does not match verifier.sha256 in the pipeline config")
    backend_name = {"verifier": f"onnx-{verifier.variant}" if verifier is not None else "pytorch",
                    "reranker": f"onnx-{reranker.variant}" if reranker is not None else "pytorch"}

    pipeline = build_pipeline(pipeline_cfg, verifier=verifier, reranker=reranker, passages=passages,
                              cache_dir=serving.get("model_cache_dir"))
    corpus_sha = hashlib.sha256(Path(retrieval["corpus"]).read_bytes()).hexdigest()
    info = {
        "verifier_sha256": expected or (model_fingerprint(pipeline_cfg["verifier"]["model_dir"])),
        "verifier_backend": backend_name["verifier"],
        "reranker": f"{retrieval['reranker_model']}@{retrieval.get('reranker_revision')}",
        "reranker_backend": backend_name["reranker"],
        "dense_model": f"{retrieval['dense_model']}@{retrieval.get('dense_revision')}",
        "relevance_floor": retrieval.get("min_rerank_score"),
        "corpus_sha256": corpus_sha,
        "corpus_passages": len(passages),
        "config_sha256": config_hash(cfg),
        "threads_per_request": threads,
        "max_concurrent_inference": int(serving["max_concurrent_inference"]),
    }
    return Loaded(pipeline=pipeline, info=info)
