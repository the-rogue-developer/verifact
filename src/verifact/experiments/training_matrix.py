"""Run the ordered, resumable FEVER, Hindi and English-control jobs."""

from __future__ import annotations

import copy
import json
import shutil
import statistics
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from ..eval.metrics import classification_metrics, decide
from ..io import read_jsonl
from ..labels import NEI, REFUTES, SUPPORTS
from ..models.classifier import Verifier
from ..models.train_classifier import train
from .checkpoints import CheckpointPause, CheckpointStore, check_disk, directory_bytes, job_identity
from .manifest import fingerprint_path, write_metadata
from .tracking import MODEL_RUN_RECORD, _commit_for_model, _git, tracking_run

STAGES = ("stage1", "hindi", "control")
EVALUATIONS = {
    "fever_dev": (False,),
    "hindi_test": (False,),
    "xfact_test": (False, True),
    "xfact_ood": (False, True),
    "xfact_hindi": (True,),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _receipt(path: Path, identity: str) -> dict | None:
    if not path.exists():
        return None
    result = _read(path)
    if result["identity"] != identity:
        raise RuntimeError(f"{path} does not match the current config, code or inputs. Use a new matrix root.")
    return result


def _model_sha(path: Path) -> str:
    return fingerprint_path(path, exclude=MODEL_RUN_RECORD)["sha256"]


def _remove_state(root: Path, identity: str) -> None:
    active = root / "active"
    marker = active / "run.json"
    if marker.is_file() and _read(marker)["identity"] == identity:
        CheckpointStore(active, identity, amp=False, begin=False).clear()


def train_job(cfg: dict, job: Path, identity: str, root: Path, scratch: Path, matrix: dict,
              publish: Callable[[], None] | None) -> dict | None:
    receipt = job / "trained.json"
    model = job / "best"
    existing = _receipt(receipt, identity)
    if existing is not None:
        if not (model / MODEL_RUN_RECORD).is_file() or existing["model_sha256"] != _model_sha(model):
            raise RuntimeError(f"Completed model failed verification: {model}")
        _remove_state(root, identity)
        print(f"Skip completed training: {job.name}", flush=True)
        return existing

    import torch

    active = root / "active"
    check_disk(root, scratch, matrix, directory_bytes(active))
    amp = torch.cuda.is_available() and cfg["train"]["fp16"]
    checkpoint = CheckpointStore(active, identity, amp=amp, publish=publish)
    job.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as work:
        local = Path(work)
        config = {**cfg, "output_dir": work, "matrix_job": {"identity": identity, "publish_to": str(job)}}
        pause = None
        with tracking_run("matrix-train", config) as run:
            run.client.set_tag(run.run_id, "matrix.job", identity)
            try:
                results = train(config, run=run, checkpoints=checkpoint)
            except CheckpointPause as exc:
                pause = str(exc)
                run.client.set_tag(run.run_id, "matrix.attempt", "paused")
            else:
                if model.exists():
                    # A prior attempt died before publishing a completed run.
                    shutil.rmtree(model)
                staging = job / ".incoming-model"
                if staging.exists():
                    shutil.rmtree(staging)
                src = local / "best"
                shutil.copytree(src, staging)
                if _model_sha(src) != _model_sha(staging):
                    raise IOError("Copied final model failed SHA-256 verification")
                staging.replace(model)
                model_record = run.model_output(model)
                write_metadata(job / "training_metrics.json", results)
        if pause is not None:
            if publish:
                publish()
            print(pause, flush=True)
            return None
        run.link_model(model, model_record)
        record = {"identity": identity, **model_record}
        write_metadata(receipt, record)
    checkpoint.clear()
    if publish:
        publish()
    return record


def evaluate_job(job: Path, record: dict, files: dict, cfg: dict) -> dict:
    model = job / "best"
    evaluation = {name: files[name]["sha256"] for name in EVALUATIONS}
    identity = job_identity({"training": record, "datasets": evaluation, "config": cfg})
    receipt = job / "evaluated.json"
    existing = _receipt(receipt, identity)
    if existing is not None:
        print(f"Skip completed evaluation: {job.name}", flush=True)
        return existing["metrics"]
    config = {**cfg, "evaluation": {"model": str(model), "datasets": evaluation, **cfg["evaluation"]}}
    with tracking_run("matrix-evaluate", config) as run:
        run.model_input(str(model))
        verifier = Verifier(str(model), batch_size=cfg["evaluation"]["batch_size"])
        results = {}
        for name, modes in EVALUATIONS.items():
            path = files[name]["path"]
            rows = read_jsonl(path)
            run.dataset(name, path, rows)
            probs = verifier.predict([r["claim"] for r in rows], [r["evidence"] for r in rows])
            gold = [r["label"] for r in rows]
            if len(probs) != len(rows):
                raise ValueError(f"Model returned an unexpected number of predictions for {name}")
            for two_way in modes:
                if two_way and (NEI in gold or not {SUPPORTS, REFUTES}.issubset(verifier.labels)):
                    raise ValueError(f"{name} is incompatible with the two-way evaluation protocol")
                mode = "2-way" if two_way else "3-way"
                key = f"{name}/{mode}"
                predicted = decide(probs, two_way)
                metrics = classification_metrics(gold, predicted, sorted(set(gold)))
                if name == "xfact_hindi":
                    recall = predicted.count(REFUTES) / len(gold)
                    run.client.log_metric(run.run_id, f"{key}/refutes_recall", recall)
                    results[key] = {"refutes_recall": recall}
                else:
                    results[key] = {name: metrics[name] for name in ("accuracy", "macro_f1")}
                run.metrics(key, metrics)
        run.artifact("matrix_metrics.json", results)
    write_metadata(receipt, {"identity": identity, "run_id": run.run_id, "metrics": results})
    return results


def render_report(seeds: dict[int, dict], profile: str, audit: dict) -> str:
    rows = [f"## Training matrix ({profile})", "",
            f"Completed seeds: {', '.join(map(str, seeds)) or 'none'}.",
            f"Stage 1 rows: {audit['files']['stage1']['rows']:,}. "
            f"Held-out overlaps excluded from the raw FEVER pool: {audit['excluded']:,}.",
            "Values are mean ± sample standard deviation. Δ is Hindi minus English control, paired by seed.",
            ""]
    if not seeds:
        return "\n".join(rows)
    rows += ["| Evaluation / metric | Stage 1 | Hindi | English control | Paired Δ |",
             "|---|---:|---:|---:|---:|"]

    def format_stats(values):
        mean = statistics.mean(values)
        return f"{mean:.4f} ± {statistics.stdev(values):.4f}" if len(values) > 1 else f"{mean:.4f}"

    example = next(iter(seeds.values()))["stage1"]
    for benchmark, metrics in example.items():
        for metric in metrics:
            stage_values = [[seed[stage][benchmark][metric] for seed in seeds.values()] for stage in STAGES]
            delta = [hindi - control for hindi, control in zip(stage_values[1], stage_values[2])]
            values = " | ".join(format_stats(values) for values in [*stage_values, delta])
            rows.append(f"| {benchmark} / {metric} | {values} |")
    rows += ["", "### Metrics by seed", "",
             "| Seed | Stage | Evaluation / metric | Value |",
             "|---:|---|---|---:|"]
    for seed, stages in seeds.items():
        for stage, benchmarks in stages.items():
            for benchmark, metrics in benchmarks.items():
                rows.extend(f"| {seed} | {stage} | {benchmark} / {metric} | {value:.4f} |"
                            for metric, value in metrics.items())
    return "\n".join(rows) + "\n"


def _pin_base_model(profile_dir: Path, model: dict) -> dict:
    path = profile_dir / "base_model.json"
    name = model["name"]
    if Path(name).is_dir():
        specification = {"name": name, "sha256": _model_sha(Path(name))}
    else:
        specification = {"name": name, "requested_revision": model.get("revision")}
    if path.exists():
        record = _read(path)
        if record["specification"] != specification:
            raise RuntimeError("Base model changed. Use a new matrix root.")
    else:
        revision = None if "sha256" in specification else _commit_for_model(name, model.get("revision"))
        record = {"specification": specification, "revision": revision}
        write_metadata(path, record)
    return {**model, "revision": record["revision"]}


def run_matrix(config: dict, continuation: dict, control: dict, audit: dict, profile: str,
               through_seed: int | None, publish: Callable[[], None] | None = None) -> dict:
    matrix = config["matrix"]
    root = Path(matrix["root"]).resolve()
    scratch = Path(matrix["scratch"]).resolve()
    profile_dir = root / profile
    if continuation != control:
        raise ValueError("Hindi and control configs must have identical training settings")
    if not config["tracking"]["enabled"]:
        raise ValueError("The training matrix requires MLflow tracking")
    seeds = matrix["seeds"]
    if through_seed is not None:
        seeds = seeds[:seeds.index(through_seed) + 1]

    commit = _git("rev-parse", "HEAD")
    tracking = {**config["tracking"], "directory": str(root / "mlruns")}
    stage1_model = _pin_base_model(profile_dir, config["model"])
    files = audit["files"]
    completed = {}
    published = False
    for seed in seeds:
        record_by_stage = {}
        for stage in STAGES:
            job = profile_dir / f"seed-{seed}" / stage
            base = config if stage == "stage1" else continuation if stage == "hindi" else control
            settings = {key: copy.deepcopy(base[key]) for key in ("task", "model", "train")}
            settings["train"]["seed"] = seed
            if profile == "smoke":
                smoke = matrix["smoke"]
                settings["train"].update(
                    max_steps=smoke["stage1_steps"] if stage == "stage1" else smoke["continuation_steps"],
                    checkpoint_steps=smoke["checkpoint_step"],
                    skip_final_resume_checkpoint=True,
                )
                if stage == "stage1":
                    settings["train"]["pause_after_checkpoint"] = smoke["checkpoint_step"]
            settings["tracking"] = tracking
            dev = "fever_dev" if stage == "stage1" else "hindi_dev"
            settings["data"] = {"train": files[stage]["path"], "dev": files[dev]["path"]}
            parent = record_by_stage.get("stage1")
            if parent:
                settings["model"]["name"] = str(profile_dir / f"seed-{seed}" / "stage1" / "best")
            else:
                settings["model"] = stage1_model
            identity = job_identity({"commit": commit, "settings": settings, "parent": parent,
                                     "train": files[stage]["sha256"], "dev": files[dev]["sha256"],
                                     "inputs": audit["input_sha256"]})
            print(f"{profile} / seed {seed} / {stage}", flush=True)
            record = train_job(settings, job, identity, root, scratch, matrix, publish)
            if record is None:
                return completed
            record_by_stage[stage] = record

        scores = {}
        eval_cfg = {"tracking": tracking, "evaluation": {"batch_size": matrix["evaluation_batch_size"]},
                    "commit": commit}
        for stage, trained in record_by_stage.items():
            scores[stage] = evaluate_job(profile_dir / f"seed-{seed}" / stage, trained, files, eval_cfg)
        completed[seed] = scores
        summary = profile_dir / "summary.json"
        previous = _read(summary)["seeds"] if summary.is_file() else {}
        if len(completed) >= len(previous):
            changed = {str(key): value for key, value in completed.items()} != previous
            report = profile_dir / "RESULTS.md"
            if changed or not report.exists():
                report.write_text(render_report(completed, profile, audit), encoding="utf-8")
                write_metadata(summary, {"profile": profile, "seeds": completed, "audit": audit})
                if publish:
                    publish()
                    published = True
    if publish and not published:
        # A restart after an upload failure can have every local receipt.
        publish()
    return completed
