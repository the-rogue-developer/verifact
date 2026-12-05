"""Export the production verifier and re-ranker to ONNX (fp32 + int8).

    python scripts/export_onnx.py --config configs/serving.yaml

Writes artifacts/onnx/{verifier,reranker}/ (git-ignored): model.onnx,
model.int8.onnx, the tokenizer and export_manifest.json. Check them with
scripts/check_onnx_parity.py before serving them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.serving.export import export_model, model_fingerprint  # noqa: E402
from verifact.serving.loader import load_serving_config  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/serving.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--only", choices=["verifier", "reranker"])
    args = parser.parse_args(argv)
    cfg = load_serving_config(args.config, args.set)
    export, pipeline = cfg["export"], cfg["pipeline"]
    out = Path(export["out_dir"])
    model_dir = pipeline["verifier"]["model_dir"]
    expected = pipeline["verifier"].get("sha256")
    if expected and model_fingerprint(model_dir) != expected:
        raise SystemExit(f"{model_dir} does not match verifier.sha256 {expected}: not exporting a different model")
    retrieval = pipeline["retrieval"]
    jobs = {"verifier": dict(source=model_dir, revision=None),
            "reranker": dict(source=retrieval["reranker_model"], revision=retrieval.get("reranker_revision"))}
    manifests = {}
    for kind, job in jobs.items():
        if args.only and kind != args.only:
            continue
        print(f"exporting {kind} from {job['source']}", flush=True)
        manifests[kind] = export_model(kind, job["source"], out / kind, revision=job["revision"],
                                       opset=export["opset"], exporters=tuple(export["exporters"]),
                                       quantisation=export[kind]["quantisation"])
        summary = {key: manifests[kind][key] for key in ("exporter", "checks")}
        summary["mb"] = {variant: round(item["bytes"] / 2**20) for variant, item in manifests[kind]["files"].items()}
        print(kind, json.dumps(summary), flush=True)
    return manifests


if __name__ == "__main__":
    main()
