"""Prepare and run paired Stage 3 continuations from the three Hindi checkpoints."""

from __future__ import annotations

import bisect
import json
import random
import statistics
from pathlib import Path
from typing import Callable

from ..data.xfact import load_xfact
from ..eval.evidence_diagnostics import score_evidence
from ..io import read_jsonl, write_jsonl
from ..labels import REFUTES, SUPPORTS
from ..models.classifier import Verifier
from .checkpoints import job_identity
from .factcheck_data import SPLITS, compare_article, label_counts, read_references
from .factcheck_nli import claim_only_baseline, claim_overlap, overlap_only_baseline
from .manifest import fingerprint_path, write_metadata
from .tracking import MODEL_RUN_RECORD, _git, tracking_run
from .training_data import check_overlap, claim_keys
from .training_matrix import train_job

ARMS = ("baseline", "factcheck", "control")
EVALUATIONS = {
    "fever_dev": (False, False), "hindi_test": (False, False),
    "xfact_test": (True, True), "xfact_ood": (True, True), "xfact_hindi": (True, True),
    "test_time": (True, True), "test_publisher": (True, True),
}
TWO_WAY = tuple(name for name, (two_way, _) in EVALUATIONS.items() if two_way)
# The headline numbers: X-Fact 2-way quality, and how many X-Fact Hindi
# (all REFUTES) claims are caught, the "Hindi means false" failure Stage 3 targets.
PRIMARY = (("xfact_test", "macro_f1"), ("xfact_hindi", "refutes_recall"))


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(model: Path) -> str:
    if not (model / "config.json").is_file():
        raise FileNotFoundError(f"Missing local Task 1.2 model checkpoint: {model}")
    return fingerprint_path(model, exclude=MODEL_RUN_RECORD)["sha256"]


def text_diagnostics(train: list[dict], evaluation: dict, settings: dict) -> tuple[dict, dict]:
    """Tag two-way rows with an overlap bucket and score the text-only baselines on them.

    The buckets show whether the verifier still works when the evidence
    shares few words with the claim (low) and when it repeats them (high).
    The claim-only and overlap-only baselines are trained on the same
    fact-check train split; the verifier's gain over them is the part that
    needs the evidence and is not a lexical shortcut.
    """
    edges, names, stopwords = settings["edges"], settings["names"], settings["stopwords"]
    if len(names) != len(edges) + 1 or edges != sorted(edges):
        raise ValueError("Overlap buckets need sorted edges and one more name than edges")
    tagged = {name: [{**row, "overlap_bucket": names[bisect.bisect_right(edges, claim_overlap(row, stopwords))]}
                     for row in rows] if name in TWO_WAY else rows for name, rows in evaluation.items()}
    tests = {name: tagged[name] for name in TWO_WAY}
    baselines = {"claim_only": claim_only_baseline({"train": train, **tests}, settings["claim_only"], TWO_WAY),
                 "overlap_only": overlap_only_baseline(train, tests, stopwords)}
    return tagged, baselines


def prepare_inputs(collection: Path, inputs: dict, target: Path, diagnostics: dict | None = None) -> dict:
    pilot = _read(collection / "report.json")
    if pilot.get("profile") != "full":
        raise ValueError("Stage 3 requires an approved full collection. Pilot data is for review.")
    ref = read_references(inputs)
    if pilot["references_sha256"] != ref.hashes:
        raise ValueError("Reference inputs differ from the collection overlap audit")
    splits = {}
    for name in SPLITS:
        path = collection / f"{name}.jsonl"
        if pilot["files"][name]["sha256"] != fingerprint_path(path)["sha256"]:
            raise ValueError(f"Fact-check {name} split changed since the overlap audit")
        rows = read_jsonl(path)
        if not rows or {row["label"] for row in rows} != {SUPPORTS, REFUTES}:
            raise ValueError(f"Fact-check {name} needs both NLI labels")
        if any(row["source"] != "google-factcheck" or ref.matches(row)
               or compare_article(row, ref.xfact_urls) for row in rows):
            raise ValueError(f"Fact-check {name} violates source or overlap restrictions")
        splits[name] = rows
    for index, name in enumerate(SPLITS):
        check_overlap(splits[name], {held: splits[held] for held in SPLITS[index + 1:]})

    xfact_test = load_xfact(inputs["xfact_test"])
    evaluation = {
        "fever_dev": read_jsonl(inputs["fever_dev"]), "hindi_test": read_jsonl(inputs["hindi_test"]),
        "xfact_test": xfact_test, "xfact_ood": load_xfact(inputs["xfact_ood"]),
        "xfact_hindi": [row for row in xfact_test if row["lang"] == "hi"],
        "test_time": splits["test_time"], "test_publisher": splits["test_publisher"],
    }
    if any(not rows for rows in evaluation.values()) or any(
        row["label"] != REFUTES for row in evaluation["xfact_hindi"]
    ):
        raise ValueError("Evaluation needs complete suites and the REFUTES-only X-Fact Hindi slice")
    baselines = None
    if diagnostics:
        evaluation, baselines = text_diagnostics(splits["train"], evaluation, diagnostics)

    forbidden = {key for name, keys in ref.claims.items() if name != "fever_train" for key in keys}
    forbidden.update(key for rows in splits.values() for row in rows for key in claim_keys(row))
    control_pool = {SUPPORTS: [], REFUTES: []}
    for row in read_jsonl(inputs["fever_train"]):
        if row["source"] != "fever" or row["lang"] != "en" or not row["id"].startswith("fever-train-"):
            raise ValueError("The Stage 3 control pool must be English FEVER train only")
        if row["label"] in control_pool and not (claim_keys(row) & forbidden):
            control_pool[row["label"]].append(row)

    paths = {}
    for name, rows in {**evaluation, "train": splits["train"], "dev": splits["dev"]}.items():
        path = target / f"{name}.jsonl"
        write_jsonl(rows, path)
        paths[name] = path
    return {"files": paths, "control_pool": control_pool, "train": splits["train"],
            "held_out": {**evaluation, "factcheck_dev": splits["dev"]}, "reference_hashes": ref.hashes,
            "text_only_baselines": baselines}


def matched_control(data: dict, seed: int, path: Path) -> Path:
    rng = random.Random(seed)
    matches = []
    seen = set()
    for label, count in label_counts(data["train"]).items():
        candidates = data["control_pool"][label]
        # Sample without replacement, and allow only one row per claim.
        pool = []
        for row in rng.sample(candidates, len(candidates)):
            keys = claim_keys(row)
            if keys and not (keys & seen):
                pool.append(row)
                seen.update(keys)
                if len(pool) == count:
                    break
        if len(pool) < count:
            raise ValueError(f"Insufficient eligible FEVER rows for the matched {label} control")
        matches.extend(pool)
    rng.shuffle(matches)
    check_overlap(matches, data["held_out"])
    check_overlap(matches, {"factcheck_train": data["train"]})
    write_jsonl(matches, path)
    return path


def evaluate(model: Path, target: Path, paths: dict, config: dict) -> dict:
    hashes = {name: fingerprint_path(paths[name])["sha256"] for name in EVALUATIONS}
    identity = job_identity({"config": config, "datasets": hashes, "model": _snapshot(model)})
    if target.is_file():
        receipt = _read(target)
        if receipt["identity"] != identity:
            raise ValueError(f"Evaluation inputs changed for {target}. Use a new Stage 3 state directory.")
        return receipt["scores"]
    with tracking_run("factcheck-evaluate", {**config, "evaluation_datasets": hashes}) as run:
        run.model_input(str(model))
        matrix = config["matrix"]
        verifier = Verifier(model, batch_size=matrix["evaluation_batch_size"])
        scores = {}
        for name, (two_way, diagnostic) in EVALUATIONS.items():
            rows = read_jsonl(paths[name])
            run.dataset(name, str(paths[name]), rows)
            buckets = [row["overlap_bucket"] for row in rows] if all("overlap_bucket" in row for row in rows) else None
            variants = score_evidence(verifier, rows, two_way=two_way,
                                      diagnostic=matrix["diagnostic"] if diagnostic else None, buckets=buckets)
            per_variant = {}
            for variant, metrics in variants.items():
                key = f"{name}/{variant}"
                run.metrics(key, metrics)
                if name == "xfact_hindi":
                    recalled = metrics["prediction_counts"].get(REFUTES, 0)
                    refutes_recall = recalled / metrics["n"]
                    original_recall = variants["original"]["prediction_counts"].get(REFUTES, 0) / metrics["n"]
                    scalars = {"refutes_recall": refutes_recall, "refutes_caught": recalled,
                               "refutes_recall_drop": original_recall - refutes_recall}
                else:
                    scalars = {metric: metrics[metric] for metric in ("accuracy", "macro_f1", "macro_f1_drop")}
                    for label in (SUPPORTS, REFUTES):
                        for metric in ("precision", "recall"):
                            scalars[f"{label}/{metric}"] = metrics["per_class"][label][metric]
                scalars["changed_evidence_rows"] = metrics["changed_evidence_rows"]
                for bucket, values in sorted(metrics.get("by_bucket", {}).items()):
                    scalars[f"overlap_{bucket}/n"] = values["n"]
                    scalars[f"overlap_{bucket}/accuracy"] = values["accuracy"]
                    for label, recall in sorted(values["recall"].items()):
                        scalars[f"overlap_{bucket}/{label}/recall"] = recall
                for metric, value in scalars.items():
                    run.client.log_metric(run.run_id, f"{key}/{metric}", value)
                per_variant[variant] = scalars
            scores[name] = per_variant
        run.artifact("stage3_summary.json", scores)
    write_metadata(target, {"identity": identity, "run_id": run.run_id, "scores": scores})
    return scores


def _describe(values):
    mean = statistics.mean(values)
    return f"{mean:.4f} ± {statistics.stdev(values):.4f}" if len(values) > 1 else f"{mean:.4f}"


def render_report(results: dict, baselines: dict | None = None) -> str:
    completed = ", ".join(str(seed) for seed in results)
    lines = ["## Stage 3 matched continuations", "", f"Completed seeds: {completed}.", "",
             "Values are mean ± sample standard deviation. Differences are paired by seed.", ""]
    header = ["| Evaluation / variant / metric | Task 1.2 Hindi | Stage 3 | FEVER control | Δ vs Hindi | Δ vs control |",
              "|---|---:|---:|---:|---:|---:|"]

    def row(name, variant, metric):
        values = [[scores[arm][name][variant][metric] for scores in results.values()] for arm in ARMS]
        baseline, stage3, control = values
        values.extend(([a - b for a, b in zip(stage3, baseline)], [a - b for a, b in zip(stage3, control)]))
        return f"| {name} / {variant} / {metric} | " + " | ".join(_describe(v) for v in values) + " |"

    if results:
        first = next(iter(results.values()))["baseline"]
        lines += ["### Primary metrics", "", *header]
        lines += [row(name, "original", metric) for name, metric in PRIMARY if name in first]
        if baselines:
            lines += ["", "### Gain over text-only baselines", "",
                      "Both baselines are trained on the fact-check train split. The claim-only model never sees "
                      "evidence; the overlap-only model sees only how many words claim and evidence share. "
                      "On X-Fact Hindi (all REFUTES) accuracy is REFUTES recall.", "",
                      "| Evaluation / metric | Majority | Claim-only | Overlap-only | Task 1.2 Hindi | Stage 3 "
                      "| Stage 3 − claim-only | Stage 3 − overlap-only |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for name in TWO_WAY:
                if name not in first or name not in baselines["claim_only"]:
                    continue
                for metric in ("accuracy", "macro_f1"):
                    model_metric = "refutes_recall" if name == "xfact_hindi" else metric
                    if name == "xfact_hindi" and metric == "macro_f1":
                        continue
                    claim, overlap = baselines["claim_only"][name][metric], baselines["overlap_only"][name][metric]
                    hindi, stage3 = ([scores[arm][name]["original"][model_metric] for scores in results.values()]
                                     for arm in ("baseline", "factcheck"))
                    majority = baselines["claim_only"][name]["majority_rate"] if metric == "accuracy" else None
                    cells = [f"{majority:.4f}" if majority is not None else "", f"{claim:.4f}", f"{overlap:.4f}",
                             _describe(hindi), _describe(stage3), _describe([v - claim for v in stage3]),
                             _describe([v - overlap for v in stage3])]
                    lines.append(f"| {name} / {metric} | " + " | ".join(cells) + " |")
        lines += ["", "### All metrics", "", *header]
        for name, variants in first.items():
            for variant, metrics in variants.items():
                lines += [row(name, variant, metric) for metric in metrics]
    return "\n".join(lines) + "\n"


def run_matrix(config: dict, data: dict, seeds: list[int], publish: Callable[[], None] | None = None) -> dict:
    if not config["tracking"]["enabled"]:
        raise ValueError("Stage 3 requires MLflow tracking")
    matrix = config["matrix"]
    root, scratch = Path(matrix["root"]).resolve(), Path(matrix["scratch"]).resolve()
    config = {**config, "tracking": {**config["tracking"], "directory": str(root / "mlruns")},
              "commit": _git("rev-parse", "HEAD")}
    run_root = root / "stage3"
    results = {}
    for seed in seeds:
        parent = Path(matrix["checkpoint_template"].format(seed=seed)).resolve()
        parent_sha = _snapshot(parent)
        job = run_root / f"seed-{seed}"
        train_paths = {"factcheck": data["files"]["train"],
                       "control": matched_control(data, seed, scratch / "control" / f"{seed}.jsonl")}
        dev = data["files"]["dev"]
        models = {"baseline": parent}
        for arm, train_path in train_paths.items():
            settings = {
                **config, "model": {**config["model"], "name": str(parent)},
                "train": {**config["train"], "seed": seed},
                "data": {"train": str(train_path), "dev": str(dev)},
            }
            identity = job_identity({"settings": settings, "parent_sha256": parent_sha,
                                     "references": data["reference_hashes"],
                                     "train": fingerprint_path(train_path)["sha256"],
                                     "dev": fingerprint_path(dev)["sha256"]})
            print(f"Stage 3 / seed {seed} / {arm}", flush=True)
            receipt = train_job(settings, job / arm, identity, root, scratch, matrix, publish)
            if receipt is None:
                return results
            models[arm] = job / arm / "best"
        results[seed] = {arm: evaluate(model, job / arm / "evaluated.json", data["files"], config)
                         for arm, model in models.items()}
        summary = run_root / "summary.json"
        if not summary.is_file() or len(_read(summary)["seeds"]) <= len(results):
            baselines = data.get("text_only_baselines")
            (run_root / "RESULTS.md").write_text(render_report(results, baselines), encoding="utf-8")
            write_metadata(summary, {"seeds": results, "text_only_baselines": baselines})
        if publish:
            publish()
    return results
