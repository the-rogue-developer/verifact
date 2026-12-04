"""Build the Task 1.4 challenge sets (evaluation only) from test-period data.

    python scripts/build_challenge_sets.py --config configs/challenge_sets.yaml

Sources: test_time and NewsMeter fact-check articles (the test period and the
held-out publisher, read from the collection report), FEVER dev and the
Hindi test set. Nothing comes from a train- or dev-period article. Every row
is checked against the Stage 3b training mix, the combined dev set and the
fact-check train/dev splits (passages and claims); the build stops if any
row would leak.

Writes the four sets and a spot-check CSV to challenge.output_dir
(git-ignored, since the rows quote publisher text) and the build report
(sizes, label and overlap balance, baselines, leak audit) to challenge.report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.eval.challenge_sets import (SETS, affirmative_pairs, article_meta, balance,  # noqa: E402
                                          contrastive_pattern_pairs,
                                          language_group, leak_audit, numeric_pairs, pattern_filters,
                                          same_topic_pairs, select_pattern_pairs, set_baselines, spotcheck_rows,
                                          tag_negation)
from verifact.experiments.factcheck_data import read_references  # noqa: E402
from verifact.experiments.factcheck_nli import IndependentScorer, candidate_rows  # noqa: E402
from verifact.experiments.factcheck_rehearsal import ARM_FILES, article_key, passage_hash  # noqa: E402
from verifact.experiments.manifest import fingerprint_path  # noqa: E402
from verifact.experiments.training_data import claim_key, claim_keys  # noqa: E402
from verifact.io import read_jsonl, write_jsonl  # noqa: E402
from verifact.labels import REFUTES, SUPPORTS  # noqa: E402

SPLITS = ("train", "dev", "test_time", "test_publisher")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/challenge_sets.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--force", action="store_true", help="Overwrite an existing build")
    parser.add_argument("--reuse", nargs="*", default=[], choices=["same_topic"],
                        help="Keep these sets from the previous build (same file hash and same config section), "
                             "e.g. same_topic, whose BM25 donor search takes about an hour on CPU")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)["challenge"]
    collection = load_config(cfg["collection_config"])
    collection_dir = Path(cfg["collection_dir"])
    output = Path(cfg["output_dir"])
    if (output / "manifest.json").exists() and not args.force:
        parser.error(f"{output} already has a build; pass --force to replace it")
    previous = json.loads(Path(cfg["report"]).read_text(encoding="utf-8")) if args.reuse else {}
    reused = {}
    for name in args.reuse:
        path = output / f"{name}.jsonl"
        if (previous.get("config", {}).get(name) != cfg[name] or previous["config"]["seed"] != cfg["seed"]
                or fingerprint_path(path)["sha256"] != previous["files"][name]):
            parser.error(f"cannot reuse {name}: its file or config section changed since the last build")
        reused[name] = (read_jsonl(path), previous["build"][name])
    stopwords = set(collection["articles"]["reasoning"]["topic_stopwords"])
    refs = collection["references"]

    # ---- splits, the test period and what must never appear in a challenge row
    splits = {name: read_jsonl(collection_dir / f"{name}.jsonl") for name in SPLITS}
    cutoffs = json.loads((collection_dir / "report.json").read_text(encoding="utf-8"))["split_cutoffs"]
    origin = {article_key(row): name for name, rows in splits.items() for row in rows}
    held_out = set(cutoffs["held_out_publishers"])

    def test_period(row: dict) -> str | None:
        known = origin.get(article_key(row))
        if known in {"train", "dev"}:
            return None
        if known:
            return known
        if row.get("publisher_domain") in held_out:
            return "unused_newsmeter"
        return "unused_test" if row.get("review_date", "")[:10] >= cutoffs["test_start"] else None

    rehearsal = Path(cfg["rehearsal_dir"])
    mix = read_jsonl(rehearsal / ARM_FILES["factcheck"])
    training_like = (mix + read_jsonl(rehearsal / ARM_FILES["control"]) + read_jsonl(rehearsal / "dev.jsonl")
                     + splits["train"] + splits["dev"])
    forbidden_passages = {passage_hash(row["evidence"]) for row in training_like}
    forbidden_claims = {key for row in training_like for key in claim_keys(row)}
    forbidden_claims |= {key for row in read_jsonl(refs["fever_train"]) for key in claim_keys(row)}
    forbidden_claims |= {key for row in read_jsonl(refs["hindi_train"]) for key in claim_keys(row)}

    def clean(row: dict) -> bool:
        return passage_hash(row["evidence"]) not in forbidden_passages and not claim_keys(row) & forbidden_claims

    articles = [row for row in candidate_rows(Path(cfg["candidates"])) if test_period(row)]
    for row in articles:
        row["origin"] = test_period(row)
    print(f"{len(articles)} test-period articles with candidate windows", flush=True)
    scorer = IndependentScorer(collection["independent_nli"], collection_dir / "independent_nli_scores.sqlite")
    sets, stats = {}, {}

    # ---- set 1: same-topic NEI
    meta = article_meta(articles, collection["title_support"])
    claims = [{**row, "origin": name, "media": meta.get(article_key(row), {}).get("media", set())}
              for name in ("test_time", "test_publisher") for row in splits[name] if clean(row)]
    donors = []
    for row in articles:
        for index, window in enumerate(row["evidence_windows"]):
            digest = passage_hash(window["text"])
            if digest not in forbidden_passages:
                donors.append({"id": f"{row['id']}#w{index}", "text": window["text"], "category": window["category"],
                               "article": article_key(row), "article_claim": row["claim"], "hash": digest,
                               "lang_group": language_group(window["text"]), **meta[article_key(row)]})
    if "same_topic" in reused:
        sets["same_topic"], stats["same_topic"] = reused["same_topic"]
    else:
        sets["same_topic"], stats["same_topic"] = same_topic_pairs(claims, donors, scorer, cfg["same_topic"],
                                                                   stopwords, cfg["seed"])
    print("same_topic", stats["same_topic"], flush=True)

    # ---- set 2: numbers and dates
    sources = [{**row, "origin": "fever_dev"} for row in read_jsonl(refs["fever_dev"]) if row["label"] == SUPPORTS]
    sources += [{**row, "origin": "hindi_test"} for row in read_jsonl(refs["hindi_test"]) if row["label"] == SUPPORTS]
    sources += [{**row, "origin": name} for name in ("test_time", "test_publisher") for row in splits[name]
                if row["label"] == SUPPORTS]
    sets["numbers"], stats["numbers"] = numeric_pairs([row for row in sources if clean(row)], cfg["numbers"],
                                                      cfg["seed"])
    print("numbers", stats["numbers"], flush=True)

    # ---- sets 3 and 4: contrastive pairs on denial / repeat-then-debunk windows
    references = read_references(refs)

    def blocked_claim(text: str) -> bool:
        return claim_key(text) in forbidden_claims or bool(references.matches({"claim": text}))

    filters = pattern_filters(cfg, stopwords)
    refutes = [row for row in articles if row["label"] == REFUTES]
    markers = collection["title_support"]["negation"]
    used = set()
    for name in ("repeat_debunk", "denial"):
        pairs, screen = contrastive_pattern_pairs(refutes, collection, scorer, blocked_claim, filters[name])
        pairs = [(row, option) for row, option in pairs if passage_hash(row["evidence"]) not in forbidden_passages]
        sets[name], selected = select_pattern_pairs(name, pairs, cfg[name]["pairs"], test_period, cfg["seed"], used)
        sets[name] = tag_negation(sets[name], markers)
        selected["affirmative_correction_pairs"] = len({row["pair_id"] for row in affirmative_pairs(sets[name])})
        used |= {row["article"] for row in sets[name]}
        stats[name] = {**screen, **selected}
        print(name, stats[name], flush=True)

    # ---- audits, balance, baselines
    audit = leak_audit(sets, forbidden_passages, forbidden_claims)
    leaks = {name: counts for name, counts in audit.items()
             if counts["passage_in_training_or_dev"] or counts["claim_in_training_or_dev"]}
    if leaks:
        raise SystemExit(f"Challenge rows leak into training or dev data: {leaks}")
    report = {"config": cfg, "config_file": args.config, "split_cutoffs": cutoffs,
              "test_period_articles": len(articles), "build": stats, "leak_audit": audit,
              "balance": {name: balance(rows, stopwords) for name, rows in sets.items()},
              "baselines": {name: set_baselines(name, rows, mix, stopwords, cfg["baselines"], markers)
                            for name, rows in sets.items() if rows}}

    output.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        write_jsonl(sets[name], output / f"{name}.jsonl")
    spot = spotcheck_rows(sets, cfg["spotcheck"]["rows"], cfg["seed"])
    spot_path = Path(cfg["spotcheck"]["output"])
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    with open(spot_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(spot[0]))
        writer.writeheader()
        writer.writerows(spot)
    report["files"] = {name: fingerprint_path(output / f"{name}.jsonl")["sha256"] for name in SETS}
    report["spotcheck"] = {"file": str(spot_path), "rows": len(spot), "go_rule": cfg["spotcheck"]["go_rule"]}
    (output / "manifest.json").write_text(json.dumps(report["files"], indent=1), encoding="utf-8")
    Path(cfg["report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["report"]).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({name: report["balance"][name]["languages"] for name in SETS}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
