"""Score fact-check candidate passages with the pinned independent NLI model (CPU or GPU).

This runs the same screening as the collector, so it scores exactly the
pairs the local selection will ask for: every safe window against the
original claim, then the corrections on windows that pass the contradiction
threshold. The output is the SQLite score cache. Copy it back and merge it
into the collection directory; the local run then finds every score cached.

Kaggle (T4):
    python scripts/score_factcheck_candidates.py \
        --candidates /kaggle/input/FACTCHECK_CANDIDATES/article_candidates.jsonl \
        --cache /kaggle/working/independent_nli_scores.sqlite \
        --set independent_nli.device=cuda independent_nli.batch_size=64

Back on the laptop:
    python scripts/score_factcheck_candidates.py --merge downloaded.sqlite \
        --cache data/processed/factchecks/full/independent_nli_scores.sqlite
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.factcheck_nli import (IndependentScorer, candidate_rows, merge_scores,  # noqa: E402
                                                screen_reviews)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/factcheck_data.yaml")
    parser.add_argument("--candidates", type=Path, help="article_candidates.jsonl or article_progress.jsonl")
    parser.add_argument("--cache", type=Path, required=True, help="SQLite score cache to fill (or merge into)")
    parser.add_argument("--merge", type=Path, help="Merge this downloaded score cache into --cache and exit")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    if args.merge:
        added = merge_scores(args.merge, args.cache)
        print(f"Merged {added} new scores into {args.cache}")
        return added
    if not args.candidates:
        parser.error("--candidates is required unless --merge is given")
    config = load_config(args.config, args.set)
    rows = candidate_rows(args.candidates)
    print(f"{len(rows)} reviews with candidate windows", file=sys.stderr, flush=True)
    started = time.monotonic()
    # No reference blocklist here, so this may score a few corrections the
    # local run later blocks. A superset is harmless; a missing score is not.
    _, audit, _ = screen_reviews(rows, config, IndependentScorer(config["independent_nli"], args.cache),
                                 lambda _: False)
    outcomes = Counter(entry["outcome"] for entry in audit)
    print(f"Scored in {(time.monotonic() - started) / 60:.1f} min; outcomes: {dict(outcomes)}")
    return outcomes


if __name__ == "__main__":
    main()
