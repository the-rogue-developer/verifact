"""Stage the serving bundle for a PRIVATE Hugging Face model repo.

    python scripts/model_bundle.py --out artifacts/bundle

The bundle keeps the repo's relative paths (data/corpus/..., artifacts/...), so the
server resolves configs/pipeline.yaml and configs/serving.yaml inside the downloaded
snapshot unchanged. It holds:
  * the verifier (PyTorch, for the fallback) and both ONNX exports,
  * the corpus (Wikipedia + demo passages only; checked here and again at startup),
  * the BM25 and FAISS indexes.
The e5 dense model and the PyTorch cross-encoder are public: they are fetched from
the Hub at their pinned revisions instead.

Upload it yourself with your WRITE token, then pin the printed commit hash in
serving.bundle.revision:
    huggingface-cli upload <you>/verifact-models artifacts/bundle . --repo-type model --private
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.experiments.manifest import fingerprint_path  # noqa: E402
from verifact.retrieval.corpus import load_corpus  # noqa: E402
from verifact.serving.export import model_fingerprint, read_manifest  # noqa: E402
from verifact.serving.loader import check_corpus_sources, load_serving_config  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/serving.yaml")
    parser.add_argument("--out", default="artifacts/bundle")
    args = parser.parse_args(argv)
    cfg = load_serving_config(args.config)
    serving, pipeline = cfg["serving"], cfg["pipeline"]
    retrieval = pipeline["retrieval"]

    check_corpus_sources(load_corpus(retrieval["corpus"]), serving["allowed_sources"])
    expected = pipeline["verifier"]["sha256"]
    if model_fingerprint(pipeline["verifier"]["model_dir"]) != expected:
        raise SystemExit("the verifier folder does not match verifier.sha256")
    for kind in ("verifier", "reranker"):
        manifest = read_manifest(serving["onnx"][kind]["dir"])
        if kind == "verifier" and manifest["source_fingerprint"] != expected:
            raise SystemExit("the ONNX verifier was exported from a different model")

    paths = [retrieval["corpus"], retrieval["index_dir"], pipeline["verifier"]["model_dir"],
             serving["onnx"]["verifier"]["dir"], serving["onnx"]["reranker"]["dir"]]
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    for path in paths:
        source, target = Path(path), out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, target)
    inventory = {path: fingerprint_path(out / path)["sha256"] for path in paths}
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps({"verifier_sha256": expected, "paths": inventory},
                                                         indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(json.dumps({"out": str(out), "gb": round(size / 2**30, 2), "paths": inventory}, indent=1))
    return inventory


if __name__ == "__main__":
    main()
