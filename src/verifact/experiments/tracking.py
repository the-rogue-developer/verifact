"""MLflow run records backed by a local directory."""

from __future__ import annotations

import json
import os
import re
import subprocess
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import platform, python_version

from ..config import load_config
from .manifest import fingerprint_path, fingerprint_rows, write_metadata

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_CONFIG = REPO_ROOT / "configs" / "experiments.yaml"
MODEL_RUN_RECORD = "verifact_run.json"
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")
_SECRET_KEY = re.compile(r"(?:^|[_-])(?:token|api[_-]?key|password|secret|credentials|authorization)$", re.I)
_PACKAGES = ("torch", "transformers", "tokenizers", "datasets", "accelerate", "scikit-learn",
             "numpy", "mlflow", "mlflow-skinny")


def _config_for_logging(value):
    if isinstance(value, dict):
        return {str(key): ("[redacted]" if _SECRET_KEY.search(str(key)) else _config_for_logging(item))
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_for_logging(item) for item in value]
    return value


def _git(*args: str) -> str:
    # Pass Python's environment explicitly. Windows libraries can unset empty
    # native environment values while Python still retains Git's value entries.
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args],
                                   env=dict(os.environ), encoding="utf-8").strip()


def _environment() -> dict:
    packages = {}
    for name in _PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {"python": python_version(), "platform": platform(), "packages": packages}


def _commit_for_model(name: str, revision: str | None) -> str:
    if revision and _HUB_COMMIT.fullmatch(revision):
        return revision

    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(name, revision=revision)
        resolved = getattr(config, "_commit_hash", None)
    except Exception:
        # A config that cannot be loaded may still have a resolvable Hub revision.
        resolved = None
    if isinstance(resolved, str) and _HUB_COMMIT.fullmatch(resolved):
        return resolved

    message = (f"Could not resolve a Hub commit for {name!r} (revision {revision or 'main'!r}) "
               "from Transformers or the Hub API. Check Hub access or pin a 40-character commit SHA in the config.")
    try:
        from huggingface_hub import HfApi

        resolved = HfApi().model_info(name, revision=revision).sha
    except Exception as exc:
        raise ValueError(message) from exc
    if isinstance(resolved, str) and _HUB_COMMIT.fullmatch(resolved):
        return resolved
    raise ValueError(message)


def _model_record_path(model: Path) -> Path:
    if model.is_dir():
        return model / MODEL_RUN_RECORD
    return model.with_name(f"{model.name}.{MODEL_RUN_RECORD}")


class ExperimentRun:
    def __init__(self, client, run_id: str, record: dict):
        self.client = client
        self.run_id = run_id
        self.record = record

    def dataset(self, role: str, path: str, rows: list[dict] | None = None) -> None:
        entry = self.record["datasets"].setdefault(role, {})
        if "file" not in entry:
            entry.update(path=str(path), file=fingerprint_path(path))
        if rows is not None:
            entry["effective_rows"] = fingerprint_rows(rows)

    def model_input(self, name: str, revision: str | None = None) -> str | None:
        model = Path(name)
        if model.exists() or model.suffix == ".joblib":
            snapshot = fingerprint_path(model, exclude=MODEL_RUN_RECORD)
            item = {"path": name, **snapshot}
            sidecar = _model_record_path(model)
            if sidecar.is_file():
                previous = json.loads(sidecar.read_text(encoding="utf-8"))
                if previous["model_sha256"] == snapshot["sha256"]:
                    item["training_run_id"] = previous["run_id"]
            self.record["input_model"] = item
            return revision
        resolved = _commit_for_model(name, revision)
        self.record["input_model"] = {"repo_id": name, "revision": resolved, "tokenizer_revision": resolved}
        return resolved

    def model_output(self, path: str | Path) -> dict:
        model = Path(path)
        snapshot = fingerprint_path(model, exclude=MODEL_RUN_RECORD)
        self.record["output_model"] = {"path": str(model), **snapshot}
        return {"run_id": self.run_id, "model_sha256": snapshot["sha256"]}

    def metrics(self, split: str, metrics: dict) -> None:
        # Keep the matrix's label order and keep class F1 distinct from report averages.
        confusion = metrics["confusion_matrix"]
        self.client.log_dict(self.run_id, confusion, f"confusion/{split}.json")
        self.client.log_dict(self.run_id, metrics, f"metrics/{split}.json")
        scalars = {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}
        for label in confusion["labels"]:
            scalars[f"f1/{label}"] = metrics["per_class"][label]["f1-score"]
        for key, value in scalars.items():
            self.client.log_metric(self.run_id, f"{split}/{key}", float(value))

    def training_loss(self, history: list[dict]) -> None:
        points = [{"step": entry["step"], "loss": entry["loss"]} for entry in history if "loss" in entry]
        summary = next((entry["train_loss"] for entry in reversed(history) if "train_loss" in entry), None)
        for point in points:
            self.client.log_metric(self.run_id, "train/loss", point["loss"], step=point["step"])
        if summary is not None:
            self.client.log_metric(self.run_id, "train/mean_loss", float(summary))
        self.client.log_dict(self.run_id, {"points": points, "mean_loss": summary}, "training/loss.json")

    def artifact(self, name: str, data: dict) -> None:
        self.client.log_dict(self.run_id, _config_for_logging(data), name)

    def link_model(self, path: str | Path, record: dict) -> None:
        write_metadata(_model_record_path(Path(path)), record)


@contextmanager
def tracking_run(kind: str, config: dict):
    settings = {**load_config(EXPERIMENT_CONFIG)["tracking"], **config.get("tracking", {})}
    if not settings["enabled"]:
        yield None
        return

    try:
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError("Install requirements-tracking.txt to enable experiment tracking") from exc

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    client = MlflowClient(tracking_uri=Path(settings["directory"]).resolve().as_uri())
    name = settings["experiment"]
    existing = client.get_experiment_by_name(name)
    if existing is None:
        try:
            experiment_id = client.create_experiment(name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment_id = client.get_experiment_by_name(name).experiment_id
    else:
        experiment_id = existing.experiment_id

    run_id = client.create_run(experiment_id, run_name=kind, tags={
        "git.commit": commit, "git.dirty": str(dirty).lower(), "run.kind": kind,
    }).info.run_id
    record = {"schema_version": 1, "run_id": run_id, "kind": kind,
              "git": {"commit": commit, "dirty": dirty}, "environment": _environment(), "datasets": {}}
    run = ExperimentRun(client, run_id, record)
    try:
        run.artifact("config.json", {**config, "tracking": settings})
        print(f"MLflow run: {run_id}")
        yield run
        run.artifact("provenance.json", record)
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    else:
        client.set_terminated(run_id, "FINISHED")
