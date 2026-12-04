"""Run the matched Stage 3 matrix after approval of the full collection."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.checkpoints import check_disk, directory_bytes  # noqa: E402
from verifact.experiments.factcheck_matrix import prepare_inputs, prepare_rehearsal, run_matrix  # noqa: E402
from verifact.experiments.kaggle_storage import publish_storage, restore_storage  # noqa: E402


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/nli_factcheck.yaml",
                        help="configs/nli_factcheck_rehearsal.yaml runs Stage 3b")
    parser.add_argument("--through-seed", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    matrix = config["matrix"]
    seeds = matrix["seeds"]
    if args.through_seed is not None:
        if args.through_seed not in seeds:
            parser.error(f"Unknown seed: {args.through_seed}")
        seeds = seeds[:seeds.index(args.through_seed) + 1]
    root, scratch = Path(matrix["root"]).resolve(), Path(matrix["scratch"]).resolve()
    if root.is_relative_to(scratch) or scratch.is_relative_to(root):
        parser.error("Use separate Stage 3 storage and scratch roots")
    for seed in seeds:
        model = Path(matrix["checkpoint_template"].format(seed=seed))
        if not (model / "config.json").is_file():
            parser.error(f"Missing local Task 1.2 Hindi checkpoint for seed {seed}: {model}")
    if matrix.get("restore_from"):
        restore_storage(root, Path(matrix["restore_from"]))
    finished = all((root / matrix.get("stage", "stage3") / f"seed-{seed}" / arm / "trained.json").is_file()
                   for seed in seeds for arm in ("factcheck", "control"))
    check_disk(root, scratch, matrix, directory_bytes(root / "active"), finished=finished)
    collection = load_config(matrix["collection_config"])
    diagnostics = {**matrix["overlap_buckets"], "claim_only": collection["claim_only_baseline"],
                   "shuffle_seed": matrix["diagnostic"]["shuffle_seed"],
                   "stopwords": set(collection["articles"]["reasoning"]["topic_stopwords"])}
    data = prepare_inputs(Path(matrix["collection_dir"]), collection["references"], scratch / "inputs", diagnostics)
    if matrix.get("rehearsal_dir"):  # Stage 3b: both arms come from the audited rehearsal build
        data = prepare_rehearsal(data, Path(matrix["rehearsal_dir"]), scratch / "inputs")
        sizes = {arm: sum(1 for _ in open(path, encoding="utf-8")) for arm, path in data["arm_files"].items()}
        print(f"Audited the {matrix.get('title', 'Stage 3b')} mix: {sizes} rows per arm", flush=True)
    print(f"Audited {len(data['train'])} fact-check training rows. Seeds: {seeds}", flush=True)
    if args.preflight:
        return data
    dataset = matrix.get("kaggle_backup_dataset")
    return run_matrix(config, data, seeds, (lambda: publish_storage(root, scratch, dataset)) if dataset else None)


if __name__ == "__main__":
    main()
