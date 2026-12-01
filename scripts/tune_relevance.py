"""Fit and log separate FEVER, KB, and combined relevance thresholds."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.eval.metrics import classification_metrics  # noqa: E402
from verifact.eval.relevance import LANGUAGES, tune_floor  # noqa: E402
from verifact.experiments.manifest import write_metadata  # noqa: E402
from verifact.experiments.tracking import tracking_run  # noqa: E402
from verifact.io import read_jsonl  # noqa: E402
from verifact.retrieval.hybrid import CrossEncoderReranker  # noqa: E402


def read_pairs(path: str, *, csv_input: bool = False) -> list[dict]:
    if csv_input:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = read_jsonl(path)
    for i, row in enumerate(rows, 1):
        value = row.get("relevant")
        if isinstance(value, str):
            label = value.strip().casefold()
            if label in {"yes", "1", "true", "no", "0", "false"}:
                value = label in {"yes", "1", "true"}
        if not isinstance(value, bool):
            raise ValueError(f"{path}, pair {i}: fill relevant with yes or no")
        if (row.get("language") not in LANGUAGES or not (row.get("claim") or "").strip()
                or not (row.get("passage") or "").strip()):
            raise ValueError(f"{path}, pair {i}: need language, claim, and passage")
        row["relevant"] = value
    return rows


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/relevance.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    cfg = config["relevance"]
    pipeline = load_config(cfg["pipeline_config"])
    retrieval = pipeline["retrieval"]
    model_name = retrieval["reranker_model"]
    config["pipeline"] = pipeline

    paths = {"fever": cfg["fever_pairs"], "kb": cfg["kb_pairs"]}
    rows = {name: read_pairs(path, csv_input=name == "kb") for name, path in paths.items()}
    rows["combined"] = rows["fever"] + rows["kb"]
    report = {}
    with tracking_run("tune-relevance", config) as run:
        revision = retrieval.get("reranker_revision")
        if run is not None:
            for name, path in paths.items():
                run.dataset(name, path, rows[name])
            revision = run.model_input(model_name, revision)
        ranker = CrossEncoderReranker(model_name, revision=revision)
        combined_scores = ranker.score_pairs([(row["claim"], row["passage"]) for row in rows["combined"]])
        n_fever = len(rows["fever"])
        scores = {"fever": combined_scores[:n_fever], "kb": combined_scores[n_fever:],
                  "combined": combined_scores}
        for name, pairs in rows.items():
            report[name] = tune_floor(pairs, scores[name])
            floor = report[name]["threshold"]
            print(f"{name}: threshold={floor:.9g} F1={report[name]['f1']:.4f} "
                  f"precision={report[name]['precision']:.4f} recall={report[name]['recall']:.4f} "
                  f"(n={len(pairs)})")
            if run is not None:
                labels = ["irrelevant", "relevant"]
                gold = [labels[row["relevant"]] for row in pairs]
                pred = [labels[score >= floor] for score in scores[name]]
                run.metrics(name, classification_metrics(gold, pred, labels))
        # The KB uses the same passage format as serving.
        report["proposed_threshold"] = report["kb"]["threshold"]
        report["reranker"] = {"name": model_name, "revision": revision}
        if run is not None:
            report["run_id"] = run.run_id
            run.artifact("relevance_tuning.json", report)

    write_metadata(Path(cfg["tuning_output"]), report)
    print(f"Wrote thresholds and score distributions to {cfg['tuning_output']}")
    return report


if __name__ == "__main__":
    main()
