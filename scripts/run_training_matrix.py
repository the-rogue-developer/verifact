"""Prepare, resume and report the fixed FEVER/Hindi/control experiment matrix."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.checkpoints import check_disk, directory_bytes  # noqa: E402
from verifact.experiments.kaggle_storage import publish_storage, restore_storage  # noqa: E402
from verifact.experiments.manifest import write_metadata  # noqa: E402
from verifact.experiments.training_data import prepare_splits  # noqa: E402
from verifact.experiments.training_matrix import STAGES, run_matrix  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/nli_fever_full.yaml")
    parser.add_argument("--profile", default="full")
    parser.add_argument("--through-seed", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    matrix = config["matrix"]
    if args.profile not in matrix["profiles"]:
        parser.error(f"Unknown profile: {args.profile}")
    if args.through_seed is not None and args.through_seed not in matrix["seeds"]:
        parser.error(f"Unknown seed: {args.through_seed}")
    root, scratch = Path(matrix["root"]).resolve(), Path(matrix["scratch"]).resolve()
    if root.is_relative_to(scratch) or scratch.is_relative_to(root):
        parser.error("Use separate storage and scratch directories")
    matrix.update(root=str(root), scratch=str(scratch))
    if matrix.get("restore_from"):
        restore_storage(root, Path(matrix["restore_from"]))
    seeds = matrix["seeds"]
    if args.through_seed is not None:
        seeds = seeds[:seeds.index(args.through_seed) + 1]
    finished_training = all((root / args.profile / f"seed-{seed}" / stage / "trained.json").is_file()
                            for seed in seeds for stage in STAGES)
    check_disk(root, scratch, matrix, directory_bytes(root / "active"), finished=finished_training)
    audit = prepare_splits(matrix["inputs"], scratch / args.profile / "inputs",
                           matrix["profiles"][args.profile], matrix["sample_seed"])
    write_metadata(root / args.profile / "split_audit.json", audit)
    print(f"Full eligible rows: {audit['eligible']:,}; excluded overlap rows: {audit['excluded']:,}; "
          f"selected rows: {audit['files']['stage1']['rows']:,}. No held-out claim overlap.", flush=True)
    if args.preflight:
        return audit

    dataset = matrix.get("kaggle_backup_dataset")
    return run_matrix(config, load_config(matrix["hindi_config"]), load_config(matrix["control_config"]),
                      audit, args.profile, args.through_seed,
                      (lambda: publish_storage(root, scratch, dataset)) if dataset else None)


if __name__ == "__main__":
    main()
