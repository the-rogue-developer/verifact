"""Save a few real article pages per publisher with the extraction logged during collection.

tests/test_factcheck_regression_pages.py re-extracts these pages offline and
requires the logged result, so extractor changes cannot silently alter other
publishers. Pages stay in the ignored data tree (publisher text is not
committed). Fetching is polite: one worker, robots.txt and the per-site delay.

    python scripts/save_regression_pages.py --collection data/processed/factchecks/full \
        --per-publisher 3 --skip-publishers factly.in
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.data.factcheck_articles import ArticleFetcher, ArticleRejected  # noqa: E402

OUT = Path("data/processed/factchecks/regression-pages")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/factcheck_data.yaml")
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--per-publisher", type=int, default=3)
    parser.add_argument("--publishers", nargs="*", default=None, help="Default: every publisher in the log")
    parser.add_argument("--require-windows", action="store_true", help="Only pick pages that produced windows")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    manifest = {row["id"]: row for row in map(json.loads, open(args.collection / "review_manifest.jsonl",
                                                                 encoding="utf-8"))}
    by_publisher = defaultdict(list)
    with open(args.collection / "article_progress.jsonl", encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            pair, error, _ = entry["outcome"]
            if error and (args.require_windows or error.startswith("article_http")):
                continue
            by_publisher[manifest[entry["id"]]["publisher_domain"]].append(entry)
    fetcher = ArticleFetcher(config["articles"])
    rng = random.Random(args.seed)
    saved = 0
    for publisher, entries in sorted(by_publisher.items()):
        if args.publishers is not None and publisher not in args.publishers:
            continue
        for entry in rng.sample(entries, min(args.per_publisher, len(entries))):
            row = manifest[entry["id"]]
            try:
                article = fetcher.fetch(row["url"], set())
            except ArticleRejected as exc:
                print(f"skip {row['url']}: {exc}", file=sys.stderr)
                continue
            folder = OUT / publisher
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{entry['id']}.html").write_text(article.html, encoding="utf-8")
            pair, error, _ = entry["outcome"]
            expected = {"id": entry["id"], "url": article.url, "publisher": publisher, "claim": row["claim"],
                        "error": error, "windows": pair["evidence_windows"] if pair else None}
            (folder / f"{entry['id']}.json").write_text(json.dumps(expected, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
            saved += 1
            print(f"saved {publisher} {row['url']}", file=sys.stderr, flush=True)
    print(f"Saved {saved} regression pages under {OUT}")


if __name__ == "__main__":
    main()
