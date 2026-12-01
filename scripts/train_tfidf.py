"""Baseline 1: TF-IDF + logistic regression (runs on CPU in seconds).

    # claim-verification baseline (claim + evidence)
    python scripts/train_tfidf.py --mode pair --train data/processed/fever/train.jsonl \
        --out artifacts/tfidf_pair.joblib

    # style baseline (text only)
    python scripts/train_tfidf.py --mode single --train data/processed/style/train.jsonl \
        --out artifacts/tfidf_style.joblib

Evaluate it with scripts/evaluate.py, like the transformer models.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.baselines.tfidf import example_to_text, save, train_tfidf  # noqa: E402
from verifact.config import load_config  # noqa: E402
from verifact.eval.metrics import classification_metrics  # noqa: E402
from verifact.experiments.tracking import EXPERIMENT_CONFIG, tracking_run  # noqa: E402
from verifact.io import read_jsonl  # noqa: E402


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=EXPERIMENT_CONFIG)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--mode", choices=["pair", "single"])
    p.add_argument("--train")
    p.add_argument("--out")
    p.add_argument("--max-train", type=int)
    p.add_argument("--C", type=float)
    args = p.parse_args(argv)
    config = load_config(args.config, args.set)
    settings = {**load_config(EXPERIMENT_CONFIG)["tfidf"], **config.get("tfidf", {})}
    for key in ("mode", "train", "out", "max_train", "C"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if settings.get("mode") not in {"pair", "single"} or not settings.get("train") or not settings.get("out"):
        p.error("provide mode (pair or single), train and out via flags or tfidf config")
    config["tfidf"] = settings
    mode, train_path, output = settings["mode"], settings["train"], settings["out"]
    with tracking_run("tfidf-train", config) as run:
        if run is not None:
            run.dataset("train", train_path)
        rows = read_jsonl(train_path)[: settings.get("max_train")]
        gold = [r["label"] for r in rows]
        print(f"training on {len(rows)} rows: {dict(Counter(gold))}")
        model = train_tfidf(rows, mode, C=settings["C"])
        save(model, output, mode)
        if run is not None:
            from sklearn.metrics import log_loss

            run.dataset("train", train_path, rows)
            texts = [example_to_text(row, mode) for row in rows]
            labels = list(model.classes_)
            run.metrics("train", classification_metrics(gold, list(model.predict(texts)), labels))
            # LogisticRegression exposes the fitted probabilities, without per-step loss.
            loss = log_loss(gold, model.predict_proba(texts), labels=labels)
            run.training_loss([{"train_loss": loss}])
            model_record = run.model_output(output)
    if run is not None:
        run.link_model(output, model_record)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
