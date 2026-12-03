"""Human spot check of derived SUPPORTS in the fact-check train split.

    # 1. Export 40 English + 20 Hindi random derived SUPPORTS for review
    python scripts/supports_spotcheck.py export --collection data/processed/factchecks/full

    # 2. Fill the "grounded" column with yes/no, then score the sheet
    python scripts/supports_spotcheck.py score --collection data/processed/factchecks/full

Scoring prints the grounded rate with a 95% Wilson interval and, for two
stricter rules, how many derived SUPPORTS each would remove per split and how
it would have treated the rows you labelled. It writes supports_spotcheck_result.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.factcheck_data import SPLITS  # noqa: E402
from verifact.experiments.factcheck_spotcheck import (export_spotcheck, grounded_rate, read_sheet,  # noqa: E402
                                                      rule_effects, stricter_rules, write_sheet)
from verifact.io import read_jsonl  # noqa: E402


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["export", "score"])
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--config", default="configs/factcheck_data.yaml")
    parser.add_argument("--english", type=int, default=40)
    parser.add_argument("--hindi", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--entailment", type=float, default=0.95, help="Stricter entailment threshold to evaluate")
    parser.add_argument("--target", type=float, default=0.80, help="Grounded rate below which rules are proposed")
    args = parser.parse_args(argv)
    sheet_path = args.collection / "supports_spotcheck.csv"
    if args.mode == "export":
        if sheet_path.exists():
            parser.error(f"{sheet_path} exists; move it away first so a filled-in sheet is never overwritten")
        train = read_jsonl(args.collection / "train.jsonl")
        sample = export_spotcheck(train, {"en": args.english, "hi": args.hindi}, args.seed)
        write_sheet(sample, sheet_path)
        lang = {row["id"]: row["lang"] for row in train}
        print(f"Wrote {len(sample)} rows ({Counter(lang[row['id']] for row in sample)}) to {sheet_path}")
        return sample
    config = load_config(args.config)
    stopwords = set(config["articles"]["reasoning"]["topic_stopwords"])
    sheet = read_sheet(sheet_path)
    splits = {name: read_jsonl(args.collection / f"{name}.jsonl") for name in SPLITS}
    result = {"grounded": grounded_rate(sheet)}
    rate = result["grounded"]["rate"]
    result["below_target"] = rate is not None and rate < args.target
    result["stricter_rules"] = rule_effects(stricter_rules(stopwords, args.entailment), splits, sheet)
    (args.collection / "supports_spotcheck_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    main()
