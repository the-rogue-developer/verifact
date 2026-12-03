"""Collect Google ClaimReview metadata for retrieval or build the fact-check dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.data.factchecks import SearchError, api_key, claim_pages  # noqa: E402
from verifact.experiments.factcheck_data import IncompleteCollection, collect_dataset, replay_reviews  # noqa: E402
from verifact.io import read_jsonl, write_jsonl  # noqa: E402


def claim_to_docs(claim: dict, lang: str) -> list[dict]:
    docs = []
    for review in claim.get("claimReview", []):
        publisher = (review.get("publisher") or {}).get("name", "")
        rating = review.get("textualRating", "")
        title = review.get("title", "")
        text = f"Claim: {claim.get('text', '')}. Fact-check by {publisher}: {rating}."
        if title:
            text += f" {title}"
        docs.append({
            "id": review.get("url") or f"{publisher}:{claim.get('text', '')[:50]}",
            "title": f"Fact-check: {publisher}", "text": text, "url": review.get("url", ""),
            "lang": review.get("languageCode", lang), "source": "factcheck:" + publisher,
            "rating": rating, "claim_date": claim.get("claimDate", ""),
        })
    return docs


def retrieval_documents(args):
    key = api_key()
    queries = Path(args.queries).read_text(encoding="utf-8").splitlines()
    docs = {}
    for query in filter(None, map(str.strip, queries)):
        try:
            for page in claim_pages(query, args.lang, max_pages=args.max_pages, page_size=100,
                                    timeout_seconds=30, delay_seconds=0.2):
                for claim in page:
                    for doc in claim_to_docs(claim, args.lang):
                        if not any(key in str(value) for value in doc.values()):
                            docs.setdefault(doc["id"], doc)
        except SearchError as exc:
            print(f"[warn] {exc}", file=sys.stderr)
    write_jsonl(docs.values(), args.out)
    print(f"Wrote {len(docs)} fact-check documents to {args.out}")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--queries", help="Legacy retrieval mode: one search query per line")
    modes.add_argument("--pilot", action="store_true", help="Collect the configured CPU pilot only")
    modes.add_argument("--replay-pilot", type=Path, help="Re-extract a saved pilot without querying Google again")
    modes.add_argument("--full", action="store_true", help="Build the full dataset after pilot approval")
    parser.add_argument("--lang", default="en", help="Legacy retrieval mode language")
    parser.add_argument("--max-pages", type=int, default=5, help="Legacy retrieval mode pages per query")
    parser.add_argument("--prepare-candidates", action="store_true",
                        help="Download and cache article windows without NLI scoring (resumable)")
    parser.add_argument("--retry-reasons", nargs="+", default=[],
                        help="With --full: re-fetch saved articles that failed for these reasons (e.g. after a fix)")
    parser.add_argument("--retry-publishers", nargs="+", default=[], help="Limit --retry-reasons to these publishers")
    parser.add_argument("--max-retry-rounds", type=int, default=1,
                        help="A page is retried at most this many times across runs")
    parser.add_argument("--rediscover", action="store_true",
                        help="With --full: query Google again instead of resuming from the saved review manifest")
    parser.add_argument("--out", help="Output file in retrieval mode, output directory otherwise")
    parser.add_argument("--config", default="configs/factcheck_data.yaml")
    parser.add_argument("--reviewed-hinglish", type=Path, help="Optional local JSONL with reviewed id and lang")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    try:
        if args.queries:
            if not args.out:
                parser.error("--queries requires --out pointing to a JSONL file")
            return retrieval_documents(args)
        if args.retry_reasons and not (args.full and args.retry_publishers):
            parser.error("--retry-reasons needs --full and --retry-publishers")
        config = load_config(args.config, args.set)
        profile = "full" if args.full else "pilot"
        limit = int(config["collection"][f"{profile}_reviews"])
        if args.pilot and not 300 <= limit <= 650:
            parser.error("The pilot review limit must be between 300 and 650")
        output = Path(args.out or f"data/processed/factchecks/{'pilot-replay' if args.replay_pilot else profile}")
        rows = replay = None
        manifest = output / "review_manifest.jsonl"
        if args.full and manifest.is_file() and not args.rediscover:
            # Resume: same reviews in the same order, no new API queries.
            rows = read_jsonl(manifest)
            replay = {"resumed_from_manifest": str(manifest), "reviews": len(rows)}
            print(f"Resuming the full collection with {len(rows)} saved reviews", file=sys.stderr, flush=True)
        if args.replay_pilot:
            if output.resolve() == args.replay_pilot.resolve():
                parser.error("Choose a separate output directory for the replay")
            rows, replay = replay_reviews(args.replay_pilot)
            if not rows or len(rows) > 650:
                parser.error("A pilot replay requires 1–650 source reviews")
            limit = len(rows)
        report = collect_dataset(config, output, limit, sources=rows, replay=replay,
                                 reviewed_hinglish=args.reviewed_hinglish, profile=profile,
                                 prepare_candidates=args.prepare_candidates,
                                 retry={"reasons": args.retry_reasons, "publishers": args.retry_publishers,
                                        "max_rounds": args.max_retry_rounds} if args.retry_reasons else None)
    except (SearchError, FileNotFoundError, ValueError, IncompleteCollection) as exc:
        parser.exit(1, f"{exc}\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Pilot review files: {output}" if profile == "pilot" else f"Dataset files: {output}")
    if args.pilot and report["reviews_seen"] < limit:
        print("Searches returned fewer unique reviews than requested. Report the observed sample size.",
              file=sys.stderr)
    return report


if __name__ == "__main__":
    main()
