"""Build the Stage 3b rehearsal mix locally, before it is uploaded for training.

    python scripts/build_rehearsal_mix.py --config configs/nli_factcheck_rehearsal.yaml

Writes to matrix.rehearsal_dir:
- nei_{train,dev,test_time}.jsonl: NEI fact-check pairs (claim + unrelated
  passage from the same split), screened by the independent NLI model;
- train_factcheck.jsonl / train_control.jsonl: the two training arms;
- dev.jsonl: the combined dev set (fact-check dev + NEI dev + Hindi dev +
  held-out FEVER train rows);
- report.json: file hashes, the NEI leak audit, the mix, overlap per label
  and a 3-way overlap-only baseline. Kaggle re-checks the hashes and audits.

The NEI screen runs the pinned independent NLI model on CPU and reuses the
collection's score cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.checkpoints import job_identity  # noqa: E402
from verifact.experiments.factcheck_matrix import prepare_inputs  # noqa: E402
from verifact.experiments.factcheck_nli import IndependentScorer  # noqa: E402
from verifact.experiments.factcheck_rehearsal import (ARM_FILES, NEI_SPLITS, OUTPUT_FILES,  # noqa: E402
                                                      audit_nei, build_mix, build_nei_pairs, mix_part,
                                                      overlap_distribution, overlap_only_baseline_3way,
                                                      passage_hash, write_report_hashes)
from verifact.io import read_jsonl, write_jsonl  # noqa: E402
from verifact.labels import NEI  # noqa: E402


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/nli_factcheck_rehearsal.yaml")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing build")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    matrix, settings = config["matrix"], config["rehearsal"]
    collection = load_config(matrix["collection_config"])
    collection_dir = Path(matrix["collection_dir"])
    target = Path(matrix["rehearsal_dir"])
    if (target / "report.json").exists() and not args.force:
        parser.error(f"{target} already has a build; pass --force to replace it")
    stopwords = set(collection["articles"]["reasoning"]["topic_stopwords"])
    refs = collection["references"]

    # prepare_inputs re-runs the Stage 3 collection audit; its evaluation copies go to scratch, not the upload.
    data = prepare_inputs(collection_dir, refs, Path(matrix["scratch"]) / "rehearsal-build")
    splits = {"train": data["train"], "dev": data["held_out"]["factcheck_dev"],
              "test_time": data["held_out"]["test_time"], "test_publisher": data["held_out"]["test_publisher"]}
    hindi_dev = read_jsonl(refs["hindi_dev"])
    external = {"fever_dev": data["held_out"]["fever_dev"], "hindi_test": data["held_out"]["hindi_test"],
                "hindi_dev": hindi_dev, "xfact_test": data["held_out"]["xfact_test"],
                "xfact_ood": data["held_out"]["xfact_ood"]}
    external_hashes = {passage_hash(row["evidence"]) for rows in external.values() for row in rows if row.get("evidence")}
    split_hashes = {name: {passage_hash(row["evidence"]) for row in rows} for name, rows in splits.items()}

    scorer = IndependentScorer(collection["independent_nli"], collection_dir / "independent_nli_scores.sqlite")
    nei, nei_stats = {}, {}
    for split in NEI_SPLITS:
        # A passage that also occurs in another split, or in any evaluation set, is never used.
        blocked = external_hashes.union(*(hashes for name, hashes in split_hashes.items() if name != split))
        nei[split], nei_stats[split] = build_nei_pairs(splits[split], split, settings["nei"]["counts"][split],
                                                       blocked, scorer, settings["nei"], stopwords,
                                                       settings["seed"])
        print(f"NEI {split}: {nei_stats[split]}", flush=True)
    audit = audit_nei(nei, splits, external)

    held_out = {**data["held_out"], "hindi_dev": hindi_dev}
    mix, mix_stats = build_mix(data["train"], nei["train"], read_jsonl(refs["fever_train"]),
                               read_jsonl(refs["hindi_train"]), held_out, settings)
    dev = ([{**row, "dev_part": "factcheck"} for row in splits["dev"]]
           + [{**row, "dev_part": "factcheck_nei"} for row in nei["dev"]]
           + [{**row, "dev_part": "hindi"} for row in hindi_dev]
           + [{**row, "dev_part": "fever"} for row in mix["fever_dev"]])

    target.mkdir(parents=True, exist_ok=True)
    for split in NEI_SPLITS:
        write_jsonl(nei[split], target / f"nei_{split}.jsonl")
    for arm, name in ARM_FILES.items():
        write_jsonl(mix["arms"][arm], target / name)
    write_jsonl(dev, target / "dev.jsonl")

    stage3b = mix["arms"]["factcheck"]
    factcheck_share = [row for row in stage3b if mix_part(row) == "factcheck"]
    test_time_3way = splits["test_time"] + nei["test_time"]
    overlap = {"mix": overlap_distribution(stage3b, stopwords),
               "by_part": {part: overlap_distribution([row for row in stage3b if mix_part(row) == part], stopwords)
                           for part in ("factcheck", "fever", "hindi")},
               "nei_by_method": {method: overlap_distribution([row for row in nei["train"]
                                                               if row["nei_method"] == method], stopwords)
                                 for method in ("random", "bm25")},
               "control": overlap_distribution(mix["arms"]["control"], stopwords)}
    tests = {"combined_dev": dev, "test_time_3way": test_time_3way,
             "test_time_nei": nei["test_time"], "factcheck_dev_3way": splits["dev"] + nei["dev"]}
    baselines = {"mix": overlap_only_baseline_3way(stage3b, tests, stopwords),
                 "factcheck_share": overlap_only_baseline_3way(factcheck_share, tests, stopwords)}
    report = {
        "config": {"rehearsal": settings, "config_file": args.config},
        "references_sha256": data["reference_hashes"],
        "collection_sha256": {name: job_identity(sorted(row["id"] for row in splits[name]))
                              for name in NEI_SPLITS},
        "nei": nei_stats, "nei_leak_audit": audit, "mix": mix_stats,
        "dev_parts": {part: sum(row["dev_part"] == part for row in dev)
                      for part in ("factcheck", "factcheck_nei", "hindi", "fever")},
        "overlap": overlap, "overlap_only_3way": baselines,
        "files": write_report_hashes(target),
    }
    assert set(report["files"]) == set(OUTPUT_FILES)
    (target / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {key: report[key] for key in ("nei_leak_audit", "mix", "dev_parts")}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({"overlap": overlap["mix"], "nei_by_method": overlap["nei_by_method"]}, indent=1))
    for name, result in baselines.items():
        print(name, {test: {key: result[test][key] for key in ("majority_rate", "macro_f1")}
                     | {"nei_recall": result[test]["recall"].get(NEI), "nei_precision": result[test]["precision"].get(NEI)}
                     for test in tests})
    return report


if __name__ == "__main__":
    main()
