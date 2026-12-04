"""Score verifiers on the Task 1.4 challenge sets (the "before" picture, and later Stage 4).

    python scripts/score_challenge_sets.py --config configs/challenge_sets.yaml

Checks each set file against the build manifest first, then writes metrics per
model and set to scoring.output (no claim or passage text, so it can be
committed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.eval.challenge_sets import SETS, score_sets  # noqa: E402
from verifact.experiments.manifest import fingerprint_path  # noqa: E402
from verifact.io import read_jsonl  # noqa: E402
from verifact.models.classifier import Verifier  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/challenge_sets.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    cfg, scoring = config["challenge"], config["scoring"]
    output = Path(cfg["output_dir"])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    sets = {}
    for name in SETS:
        path = output / f"{name}.jsonl"
        if fingerprint_path(path)["sha256"] != manifest[name]:
            raise SystemExit(f"{path} changed since it was built and audited")
        sets[name] = read_jsonl(path)
    report = {"set_sha256": manifest, "claim_threshold": scoring["claim_threshold"], "models": {}}
    for name, model_dir in scoring["models"].items():
        run = json.loads((Path(model_dir) / "verifact_run.json").read_text(encoding="utf-8"))
        print(f"Scoring {name} ({model_dir})", flush=True)
        report["models"][name] = {"model_dir": model_dir, **run,
                                  "sets": score_sets(Verifier(model_dir), sets, scoring["claim_threshold"])}
    Path(scoring["output"]).parent.mkdir(parents=True, exist_ok=True)
    Path(scoring["output"]).write_text(json.dumps(report, indent=1), encoding="utf-8")
    for set_name in SETS:
        for name, entry in report["models"].items():
            result = entry["sets"][set_name]
            extra = (f" confident-verdict(NEI half) {result['confident_verdict_rate_nei_half']:.3f}"
                     if set_name == "same_topic" else f" two-way F1 {result['two_way']['macro_f1']:.3f}")
            print(f"{set_name:14} {name:24} macro-F1 {result['macro_f1']:.3f} acc {result['accuracy']:.3f}{extra}")
    return report


if __name__ == "__main__":
    main()
