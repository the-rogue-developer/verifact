"""Build FEVER-style pairs or export top KB candidates for manual labeling."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.eval.relevance import fever_pairs  # noqa: E402
from verifact.io import read_jsonl, write_jsonl  # noqa: E402
from verifact.pipeline.build import build_retriever  # noqa: E402
from verifact.preprocess.clean import clean_text  # noqa: E402
from verifact.retrieval.corpus import passage_text  # noqa: E402

KB_FIELDS = ["claim_id", "claim", "language", "rank", "passage_id", "passage", "source", "url", "relevant"]


def kb_pairs(retriever, claims: dict, top_k: int) -> list[dict]:
    queries = list(claims["demo_claims"])
    for language, extra in claims["extra_claims"].items():
        queries.extend({"id": f"kb-{language}-{i:02}", "claim": claim, "language": language}
                       for i, claim in enumerate(extra, 1))

    result = []
    for query in queries:
        claim = clean_text(query["claim"])
        for rank, passage in enumerate(retriever.search(claim, k=top_k), 1):
            result.append({"claim_id": query["id"], "claim": claim, "language": query["language"],
                           "rank": rank, "passage_id": passage["id"], "passage": passage_text(passage),
                           "source": passage.get("source", ""), "url": passage.get("url", ""), "relevant": ""})
    return result


def load_fever_inputs(paths: dict, optional: list[str], parser: argparse.ArgumentParser) -> dict:
    """Read the FEVER inputs per language, skipping missing *optional* ones with a warning.

    The Hindi FEVER dev set (machine-translated, built on Colab) can be lost with
    the Colab session and must not be re-translated just for this, so it can be
    listed under ``optional_fever_inputs``. A missing required input (English)
    is still an error, so a typo in a path can't silently drop a language.
    """
    inputs = {}
    for language, path in paths.items():
        if Path(path).is_file():
            inputs[language] = read_jsonl(path)
        elif language in optional:
            print(f"WARNING: optional FEVER input for '{language}' not found at {path}; "
                  f"building FEVER relevance pairs WITHOUT '{language}'. The FEVER threshold and its "
                  f"score distribution will not cover this language (the KB set still does).",
                  file=sys.stderr)
        else:
            parser.error(f"required FEVER input for '{language}' not found: {path}")
    if not inputs:
        parser.error("no FEVER inputs found")
    return inputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["fever", "kb"])
    parser.add_argument("--config", default="configs/relevance.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--overwrite", action="store_true", help="replace an existing KB annotation CSV")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)["relevance"]

    if args.kind == "fever":
        inputs = load_fever_inputs(cfg["fever_inputs"], cfg.get("optional_fever_inputs") or [], parser)
        rows = fever_pairs(inputs, seed=cfg["seed"], positives_per_label=cfg["positives_per_label"],
                           negative_candidates=cfg["negative_candidates"],
                           max_donor_token_overlap=cfg["max_donor_token_overlap"])
        path = Path(cfg["fever_pairs"])
        write_jsonl(rows, path)
    else:
        path = Path(cfg["kb_pairs"])
        if path.exists() and not args.overwrite:
            parser.error(f"{path} already exists; keep your annotations or use --overwrite")
        pipeline = load_config(cfg["pipeline_config"])
        if not pipeline["retrieval"].get("use_reranker"):
            parser.error("KB candidate export requires the deployment re-ranker")
        retriever = build_retriever(pipeline)
        rows = kb_pairs(retriever, load_config(cfg["claims_config"]), cfg["kb_top_k"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=KB_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(rows)} pairs to {path}")


if __name__ == "__main__":
    main()
