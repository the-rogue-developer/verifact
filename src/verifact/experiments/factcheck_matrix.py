"""Prepare and run paired Stage 3 continuations from the three Hindi checkpoints."""

from __future__ import annotations

import bisect
import json
import random
import statistics
from collections.abc import Callable
from pathlib import Path

from ..data.xfact import load_xfact
from ..eval.evidence_diagnostics import score_evidence
from ..io import read_jsonl, write_jsonl
from ..labels import NEI, REFUTES, SUPPORTS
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
    # Stage 3b only: test_time plus NEI pairs built from test_time articles, decided
    # three-way, so NEI over-prediction on real fact-check pairs shows up too.
    "test_time_3way": (False, False),
}
TWO_WAY = tuple(name for name, (two_way, _) in EVALUATIONS.items() if two_way)
# The headline numbers: X-Fact 2-way quality, and how many X-Fact Hindi
# (all REFUTES) claims are caught, the "Hindi means false" failure Stage 3 targets.
PRIMARY = (("xfact_test", "macro_f1"), ("xfact_hindi", "refutes_recall"))
XFACT = ("xfact_test", "xfact_ood", "xfact_hindi")
ARM_NAMES = {"baseline": "Task 1.2 Hindi", "factcheck": "Stage 3", "control": "FEVER control"}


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
                 "overlap_only": overlap_only_baseline(train, tests, stopwords, settings.get("shuffle_seed"))}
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
    hashes = {name: fingerprint_path(paths[name])["sha256"] for name in EVALUATIONS if name in paths}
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
            if name not in hashes:
                continue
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
                    # NEI is reported wherever the gold set has it (FEVER dev, Hindi test):
                    # 2-label continuation training can make a 3-label model forget it.
                    for label in (SUPPORTS, REFUTES, NEI):
                        if label == NEI and label not in metrics["confusion_matrix"]["labels"]:
                            continue
                        for metric in ("precision", "recall"):
                            scalars[f"{label}/{metric}"] = metrics["per_class"][label][metric]
                        if label == NEI:  # for the 95% interval on the small Hindi test
                            scalars[f"{NEI}/support"] = metrics["per_class"][NEI]["support"]
                scalars["changed_evidence_rows"] = metrics["changed_evidence_rows"]
                if two_way:
                    # A model that learnt "rumour-style claim -> REFUTES" over-predicts REFUTES.
                    scalars["predicted_refutes_rate"] = metrics["prediction_counts"].get(REFUTES, 0) / metrics["n"]
                    scalars["gold_refutes_rate"] = sum(row["label"] == REFUTES for row in rows) / len(rows)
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


def _mean(values):
    return statistics.mean(values) if values else None


def xfact_section(results: dict, baselines: dict | None, check: dict, names: dict | None = None) -> list[str]:
    """Per-label recall, REFUTES rates and shuffled evidence on X-Fact, and the "is the gain real?" check.

    Claims alone separate fact-check labels well (headline-style corrections
    vs rumour-style claims), so a model can raise X-Fact Hindi REFUTES recall
    by predicting REFUTES for anything rumour-like. A real gain needs three
    things: REFUTES recall up, SUPPORTS recall not collapsing, and shuffled
    evidence scoring clearly worse than the real evidence.
    """
    names = names or ARM_NAMES
    seeds = list(results.values())

    def model(arm, name, variant, metric):
        return [scores[arm][name][variant][metric] for scores in seeds]

    def cell(values):
        return _describe(values) if values else "n/a"

    lines = ["", "### X-Fact: per-label recall, REFUTES rate and shuffled evidence", "",
             "Gold REFUTES rate is in the header. On X-Fact Hindi (all REFUTES) SUPPORTS recall does not exist "
             "and REFUTES recall replaces macro-F1. The claim-only baseline ignores evidence, so shuffling cannot "
             "change it.", ""]
    for name in XFACT:
        if name not in seeds[0]["baseline"]:
            continue
        hindi = name == "xfact_hindi"
        main = "refutes_recall" if hindi else "macro_f1"
        gold = seeds[0]["baseline"][name]["original"]["gold_refutes_rate"]
        lines += [f"**{name}** (gold REFUTES rate {gold:.4f})", "",
                  f"| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | {main} real | {main} shuffled |",
                  "|---|---:|---:|---:|---:|---:|"]
        for label, key in (("Claim-only", "claim_only"), ("Overlap-only", "overlap_only")):
            scores = (baselines or {}).get(key, {}).get(name)
            if not scores or "recall" not in scores:
                continue
            real = scores["recall"][REFUTES] if hindi else scores["macro_f1"]
            shuffled = scores.get("shuffled_evidence")
            shuffled = ((shuffled["recall"][REFUTES] if hindi else shuffled["macro_f1"]) if shuffled
                        else None)
            supports = scores["recall"].get(SUPPORTS)
            lines.append(f"| {label} | {'n/a' if supports is None else f'{supports:.4f}'} | "
                         f"{scores['recall'][REFUTES]:.4f} | {scores['predicted_refutes_rate']:.4f} | {real:.4f} | "
                         + ("same (ignores evidence)" if key == "claim_only" else
                            "n/a" if shuffled is None else f"{shuffled:.4f}") + " |")
        for arm, label in names.items():
            refutes = model(arm, name, "original", "refutes_recall" if hindi else f"{REFUTES}/recall")
            supports = [] if hindi else model(arm, name, "original", f"{SUPPORTS}/recall")
            lines.append(f"| {label} | {cell(supports)} | {cell(refutes)} | "
                         f"{cell(model(arm, name, 'original', 'predicted_refutes_rate'))} | "
                         f"{cell(model(arm, name, 'original', main))} | "
                         f"{cell(model(arm, name, 'shuffled_evidence', main))} |")
        lines.append("")

    max_drop, min_shuffle = check["max_supports_recall_drop"], check["min_shuffle_macro_f1_drop"]
    lines += ["### Is the X-Fact gain real?", "",
              f"{names['factcheck']} vs {names['baseline']}, paired by seed. PASS needs: REFUTES recall up; "
              f"SUPPORTS recall down by at most {max_drop:.2f}; {names['factcheck']} macro-F1 with shuffled "
              f"evidence at least {min_shuffle:.2f} below "
              "real evidence. X-Fact Hindi has no SUPPORTS and its shuffled evidence still comes from debunks, so "
              "its gain counts as real only if X-Fact test passes all three checks.", "",
              "| Check | " + " | ".join(name for name in XFACT if name in seeds[0]["baseline"]) + " |",
              "|---|" + "---:|" * sum(name in seeds[0]["baseline"] for name in XFACT)]
    verdicts = {}

    def judge(values, passed):
        return f"{'PASS' if passed else 'FAIL'} ({_describe(values)})"

    rows = {"REFUTES recall up": {}, "SUPPORTS recall not collapsing": {}, "Shuffled evidence clearly worse": {},
            "REFUTES recall vs claim-only baseline (context, not judged)": {}}
    for name in XFACT:
        if name not in seeds[0]["baseline"]:
            continue
        hindi = name == "xfact_hindi"
        key = "refutes_recall" if hindi else f"{REFUTES}/recall"
        gain = [a - b for a, b in zip(model("factcheck", name, "original", key), model("baseline", name, "original", key))]
        results_for = [bool(gain) and _mean(gain) > 0]
        rows["REFUTES recall up"][name] = judge(gain, results_for[0])
        if hindi:
            rows["SUPPORTS recall not collapsing"][name] = "n/a (no SUPPORTS)"
            rows["Shuffled evidence clearly worse"][name] = "reported above, not judged"
        else:
            change = [a - b for a, b in zip(model("factcheck", name, "original", f"{SUPPORTS}/recall"),
                                            model("baseline", name, "original", f"{SUPPORTS}/recall"))]
            drop = [a - b for a, b in zip(model("factcheck", name, "original", "macro_f1"),
                                          model("factcheck", name, "shuffled_evidence", "macro_f1"))]
            results_for += [_mean(change) >= -max_drop, _mean(drop) >= min_shuffle]
            rows["SUPPORTS recall not collapsing"][name] = judge(change, results_for[1])
            rows["Shuffled evidence clearly worse"][name] = judge(drop, results_for[2])
        verdicts[name] = all(results_for)
        # Claims alone already reach high X-Fact REFUTES recall, so this shows
        # how much of the Stage 3 recall the claim text could explain.
        claim_only = ((baselines or {}).get("claim_only", {}).get(name) or {}).get("recall", {}).get(REFUTES)
        rows["REFUTES recall vs claim-only baseline (context, not judged)"][name] = (
            "n/a" if claim_only is None else
            _describe([value - claim_only for value in model("factcheck", name, "original", key)]))
    for check_name, cells in rows.items():
        lines.append(f"| {check_name} | " + " | ".join(cells.values()) + " |")
    if "xfact_hindi" in verdicts and "xfact_test" in verdicts:
        verdicts["xfact_hindi"] = verdicts["xfact_hindi"] and verdicts["xfact_test"]
    lines += ["", "Verdict: " + "; ".join(f"{name} gain {'real' if ok else 'NOT shown to be real'}"
                                          for name, ok in verdicts.items()) + "."]
    return lines


def success_section(results: dict, criteria: dict, names: dict) -> list[str]:
    """The pre-registered Stage 3b success criteria, judged on the mean over seeds.

    Regressions are paired by seed against the start checkpoint. Hindi-test
    NEI recall is a soft check: with 142 NEI claims a single seed moves it by
    0.007 per claim, so the table shows a 95% Wilson interval.
    """
    from .factcheck_spotcheck import wilson_interval

    seeds = list(results.values())

    def values(arm, name, metric):
        return [scores[arm][name]["original"][metric] for scores in seeds]

    def paired(name, metric):
        return [a - b for a, b in zip(values("factcheck", name, metric), values("baseline", name, metric))]

    nei = f"{NEI}/recall"
    drop = criteria["max_regression"]
    rows = []

    def add(check, value_cells, passed, soft=False):
        verdict = ("PASS" if passed else "FAIL") + (" (soft)" if soft else "")
        rows.append(f"| {check} | " + " | ".join(value_cells) + f" | {verdict} |")
        return passed

    def cells(name, metric):
        return [_describe(values(arm, name, metric)) for arm in ("baseline", "factcheck", "control")]

    hard = []
    for name, label in (("fever_dev", "FEVER dev"), ("hindi_test", "Hindi test")):
        change = paired(name, "macro_f1")
        hard.append(add(f"{label} macro-F1 ≥ start − {drop:.2f} (Δ {_describe(change)})", cells(name, "macro_f1"),
                        _mean(change) >= -drop))
    hard.append(add(f"FEVER dev NEI recall ≥ {criteria['fever_nei_recall']:.2f}", cells("fever_dev", nei),
                    _mean(values("factcheck", "fever_dev", nei)) >= criteria["fever_nei_recall"]))
    recall = _mean(values("factcheck", "hindi_test", nei))
    support = int(seeds[0]["factcheck"]["hindi_test"]["original"][f"{NEI}/support"])
    low, high = wilson_interval(round(recall * support), support)
    add(f"Hindi test NEI recall ≥ {criteria['hindi_nei_recall']:.2f} (n = {support}, 95% CI {low:.3f}–{high:.3f})",
        cells("hindi_test", nei), recall >= criteria["hindi_nei_recall"], soft=True)
    for name, label in (("test_time", "test_time"), ("test_publisher", "NewsMeter holdout")):
        hard.append(add(f"{label} macro-F1 ≥ {criteria['in_domain_macro_f1']:.2f}", cells(name, "macro_f1"),
                        _mean(values("factcheck", name, "macro_f1")) >= criteria["in_domain_macro_f1"]))
    for name, label in (("test_time", "test_time"), ("test_publisher", "NewsMeter holdout")):
        gain = [a - b for a, b in zip(values("factcheck", name, "macro_f1"), values("control", name, "macro_f1"))]
        hard.append(add(f"{label}: {names['factcheck']} beats control (Δ {_describe(gain)})",
                        cells(name, "macro_f1"), _mean(gain) > 0))
    lines = ["### Success criteria", "",
             f"Fixed before the run. Mean over seeds; regressions are paired by seed against {names['baseline']}.",
             "", f"| Criterion | {names['baseline']} | {names['factcheck']} | {names['control']} | Result |",
             "|---|---:|---:|---:|---|", *rows, "",
             f"Verdict: {names['factcheck']} " + ("meets" if all(hard) else "does NOT meet")
             + " the success criteria (the soft Hindi NEI check is reported separately)."]
    if "test_time_3way" in seeds[0]["factcheck"]:
        lines += ["", "**test_time with NEI pairs, decided three-way** (reported, not judged). The NEI pairs "
                      "share few words with their claims: an overlap-only baseline trained with such pairs found "
                      "91–95% of them, so NEI recall here is not a meaningful test. NEI precision and the "
                      "SUPPORTS/REFUTES recalls show whether the model calls real fact-check evidence NEI.", "",
                  f"| Metric | {names['baseline']} | {names['factcheck']} | {names['control']} |", "|---|---:|---:|---:|"]
        for metric in ("macro_f1", f"{NEI}/recall", f"{NEI}/precision", f"{SUPPORTS}/recall", f"{REFUTES}/recall"):
            lines.append(f"| {metric} | " + " | ".join(cells("test_time_3way", metric)) + " |")
    return lines


def rehearsal_section(report: dict) -> list[str]:
    """The training mix, overlap per label and the 3-way overlap-only baseline, from the build report."""
    mix = report["mix"]
    lines = ["", "### Training mix", "",
             f"Rows per arm: {mix['total']} (fact-check {mix['parts']['factcheck']}, FEVER {mix['parts']['fever']} "
             f"+ {mix['parts'].get('fever_extra_nei', 0)} extra FEVER NEI, Hindi {mix['parts']['hindi']}). "
             f"Labels: {mix['labels']['factcheck']}. The control replaces the "
             f"fact-check share with FEVER rows {mix['control_replacement']}.", "",
             "| Label | n | Mean overlap | Deciles (10th…90th) |", "|---|---:|---:|---|"]
    for label, values in report["overlap"]["mix"].items():
        lines.append(f"| {label} | {values['n']} | {values['mean']:.3f} | "
                     + " ".join(f"{value:.2f}" for value in values["deciles"]) + " |")
    baseline = report["overlap_only_3way"]["mix"]
    lines += ["", "3-way overlap-only baseline (trained on the Stage 3b mix):", "",
              "| Set | Majority | Macro-F1 | NEI recall | NEI precision |", "|---|---:|---:|---:|---:|"]
    for name, scores in baseline.items():
        if isinstance(scores, dict) and "macro_f1" in scores:
            lines.append(f"| {name} | {scores['majority_rate']:.3f} | {scores['macro_f1']:.3f} | "
                         f"{scores['recall'].get(NEI, 0):.3f} | {scores['precision'].get(NEI, 0):.3f} |")
    return lines


def prepare_rehearsal(data: dict, rehearsal_dir: Path, target: Path) -> dict:
    """Add the audited Stage 3b files to the Stage 3 inputs.

    The mix is built locally (the NEI screen needs the independent NLI model)
    and uploaded with a report of its hashes. Here every file is checked
    against that report and the collection, and the leak and claim-overlap
    audits run again before anything trains.
    """
    from .factcheck_rehearsal import ARM_FILES, NEI_SPLITS, audit_nei, load_rehearsal

    report = _read(rehearsal_dir / "report.json")
    if report["references_sha256"] != data["reference_hashes"]:
        raise ValueError("The rehearsal mix was built from different reference files")
    files = load_rehearsal(rehearsal_dir, report)
    splits = {"train": data["train"], "dev": data["held_out"]["factcheck_dev"],
              "test_time": data["held_out"]["test_time"], "test_publisher": data["held_out"]["test_publisher"]}
    for name in ("train", "dev", "test_time"):
        if report["collection_sha256"][name] != job_identity(sorted(row["id"] for row in splits[name])):
            raise ValueError(f"The rehearsal mix was built from a different fact-check {name} split")
    nei = {split: files[f"nei_{split}.jsonl"] for split in NEI_SPLITS}
    external = {name: data["held_out"][name] for name in ("fever_dev", "hindi_test", "xfact_test", "xfact_ood")}
    audit_nei(nei, splits, external)
    held_out = {name: rows for name, rows in data["held_out"].items()}
    for name in ARM_FILES.values():
        check_overlap(files[name], {**held_out, "combined_dev": files["dev.jsonl"]})
    test_3way = [{key: value for key, value in row.items() if key != "overlap_bucket"}
                 for row in data["held_out"]["test_time"]] + nei["test_time"]
    paths = {**data["files"], "dev": rehearsal_dir / "dev.jsonl", "test_time_3way": target / "test_time_3way.jsonl"}
    write_jsonl(test_3way, paths["test_time_3way"])
    return {**data, "files": paths, "arm_files": {arm: rehearsal_dir / name for arm, name in ARM_FILES.items()},
            "held_out": {**data["held_out"], "test_time_3way": test_3way}, "rehearsal_report": report}


def render_report(results: dict, baselines: dict | None = None, check: dict | None = None,
                  criteria: dict | None = None, names: dict | None = None, title: str = "Stage 3",
                  rehearsal: dict | None = None) -> str:
    names = names or ARM_NAMES
    completed = ", ".join(str(seed) for seed in results)
    lines = [f"## {title} matched continuations", "", f"Completed seeds: {completed}.", "",
             "Values are mean ± sample standard deviation. Differences are paired by seed.", ""]
    header = [f"| Evaluation / variant / metric | {names['baseline']} | {names['factcheck']} | {names['control']} "
              "| Δ vs start | Δ vs control |", "|---|---:|---:|---:|---:|---:|"]

    def row(name, variant, metric):
        values = [[scores[arm][name][variant][metric] for scores in results.values()] for arm in ARMS]
        baseline, stage3, control = values
        values.extend(([a - b for a, b in zip(stage3, baseline)], [a - b for a, b in zip(stage3, control)]))
        return f"| {name} / {variant} / {metric} | " + " | ".join(_describe(v) for v in values) + " |"

    if results:
        first = next(iter(results.values()))["baseline"]
        if criteria:  # Stage 3b judges regressions and NEI first; X-Fact is reported, not judged
            lines += success_section(results, criteria, names)
            if rehearsal:
                lines += rehearsal_section(rehearsal)
            lines += ["", "### X-Fact primary metrics (reported, not judged)", "", *header]
        else:
            lines += ["### Primary metrics", "", *header]
        lines += [row(name, "original", metric) for name, metric in PRIMARY if name in first]
        if check:
            lines += xfact_section(results, baselines, check, names)
        if baselines:
            lines += ["", "### Gain over text-only baselines", "",
                      "Both baselines are trained on the fact-check train split. The claim-only model never sees "
                      "evidence; the overlap-only model sees only how many words claim and evidence share. "
                      "On X-Fact Hindi (all REFUTES) accuracy is REFUTES recall.", "",
                      f"| Evaluation / metric | Majority | Claim-only | Overlap-only | {names['baseline']} | "
                      f"{names['factcheck']} | {names['factcheck']} − claim-only | {names['factcheck']} − overlap-only |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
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
    stage = matrix.get("stage", "stage3")
    title = matrix.get("title", "Stage 3")
    names = {**ARM_NAMES, **matrix.get("arm_names", {})}
    run_root = root / stage
    results = {}
    for seed in seeds:
        parent = Path(matrix["checkpoint_template"].format(seed=seed)).resolve()
        parent_sha = _snapshot(parent)
        job = run_root / f"seed-{seed}"
        # Stage 3b brings both arms as audited files (one fixed mix for all seeds);
        # Stage 3 samples its FEVER control per seed.
        train_paths = dict(data["arm_files"]) if data.get("arm_files") else {
            "factcheck": data["files"]["train"],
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
            print(f"{title} / seed {seed} / {arm}", flush=True)
            receipt = train_job(settings, job / arm, identity, root, scratch, matrix, publish)
            if receipt is None:
                return results
            models[arm] = job / arm / "best"
        results[seed] = {arm: evaluate(model, job / arm / "evaluated.json", data["files"], config)
                         for arm, model in models.items()}
        summary = run_root / "summary.json"
        if not summary.is_file() or len(_read(summary)["seeds"]) <= len(results):
            baselines = data.get("text_only_baselines")
            report = render_report(results, baselines, matrix.get("gain_check"), matrix.get("success_criteria"),
                                   names, title, data.get("rehearsal_report"))
            (run_root / "RESULTS.md").write_text(report, encoding="utf-8")
            write_metadata(summary, {"seeds": results, "text_only_baselines": baselines,
                                     "rehearsal_report": data.get("rehearsal_report")})
        if publish:
            publish()
    return results
