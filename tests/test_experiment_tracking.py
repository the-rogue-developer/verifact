import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from verifact.experiments.tracking import MODEL_RUN_RECORD, _commit_for_model, tracking_run
from verifact.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _entrypoint(name):
    return runpy.run_path(str(ROOT / "scripts" / name))["main"]


def _artifact(client, run_id, file, tmp_path):
    stored = client.download_artifacts(run_id, file, dst_path=str(tmp_path))
    return json.loads(Path(stored).read_text(encoding="utf-8"))


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    directory = tmp_path / "mlruns"
    tracking = {"enabled": True, "directory": directory.as_posix(), "experiment": "verifact-test"}
    return tracking, mlflow.MlflowClient(tracking_uri=directory.as_uri())


@pytest.mark.parametrize("config_error", [None, OSError("config unavailable")])
def test_model_commit_falls_back_to_hub(monkeypatch, config_error):
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    config = Mock(return_value=SimpleNamespace(), side_effect=config_error)
    model_info = Mock(return_value=SimpleNamespace(sha="b" * 40))
    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(HfApi, "model_info", model_info)

    assert _commit_for_model("org/re-ranker", "release") == "b" * 40
    config.assert_called_once_with("org/re-ranker", revision="release")
    model_info.assert_called_once_with("org/re-ranker", revision="release")


def test_model_commit_prefers_pin_and_then_config_hash(monkeypatch):
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    config = Mock(return_value=SimpleNamespace(_commit_hash="a" * 40))
    model_info = Mock()
    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(HfApi, "model_info", model_info)

    assert _commit_for_model("org/model", "c" * 40) == "c" * 40
    config.assert_not_called()
    assert _commit_for_model("org/model", None) == "a" * 40
    model_info.assert_not_called()


def test_model_commit_explains_when_both_lookups_fail(monkeypatch):
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    monkeypatch.setattr(AutoConfig, "from_pretrained", Mock(side_effect=OSError("offline")))
    hub_error = OSError("Hub unavailable")
    monkeypatch.setattr(HfApi, "model_info", Mock(side_effect=hub_error))

    with pytest.raises(ValueError, match=r"org/model.*release.*pin a 40-character commit SHA") as error:
        _commit_for_model("org/model", "release")
    assert error.value.__cause__ is hub_error


def test_disabled_tracking_needs_no_store(tmp_path):
    with tracking_run("test", {"tracking": {"enabled": False, "directory": str(tmp_path / "unused")}}) as run:
        assert run is None
    assert not (tmp_path / "unused").exists()


def test_local_transformer_training_and_evaluation(store, tiny_model_dir, sample_dir, tmp_path):
    tracking, client = store
    train = sample_dir / "nli_train.jsonl"
    dev = sample_dir / "nli_dev.jsonl"
    output = tmp_path / "checkpoint"
    config = {
        "task": {"type": "pair"},
        "model": {"name": str(tiny_model_dir), "max_length": 64},
        "data": {"train": str(train), "dev": str(dev)},
        "train": {"epochs": 1, "batch_size": 8, "fp16": False, "seed": 42},
        "output_dir": str(output),
        "tracking": tracking,
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    _entrypoint("train.py")(["--config", str(path), "--set", "data.max_train=12"])
    model = output / "best"
    sidecar = json.loads((model / MODEL_RUN_RECORD).read_text(encoding="utf-8"))
    train_id = sidecar["run_id"]
    downloaded = tmp_path / "download"
    downloaded.mkdir()

    record = _artifact(client, train_id, "provenance.json", downloaded)
    assert len(record["git"]["commit"]) == 40
    assert record["datasets"]["train"]["file"]["sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
    assert record["datasets"]["train"]["effective_rows"]["n"] == 12
    cfg = _artifact(client, train_id, "config.json", downloaded)
    assert cfg["data"]["max_train"] == 12
    assert _artifact(client, train_id, "training/loss.json", downloaded)["points"]
    assert client.get_metric_history(train_id, "train/loss")
    assert "dev/f1/REFUTES" in client.get_run(train_id).data.metrics

    evaluate = _entrypoint("evaluate.py")
    cli = ["--model", str(model), "--data", str(dev), "--two-way"]
    baseline = evaluate(cli)
    eval_cfg = tmp_path / "eval.yaml"
    eval_cfg.write_text(yaml.safe_dump({"tracking": tracking}), encoding="utf-8")
    assert evaluate(["--config", str(eval_cfg), *cli]) == baseline
    exp_id = client.get_experiment_by_name(tracking["experiment"]).experiment_id
    [eval_run] = client.search_runs([exp_id], "tags.`run.kind` = 'evaluate'")
    eval_id = eval_run.info.run_id
    eval_record = _artifact(client, eval_id, "provenance.json", downloaded)
    assert eval_record["input_model"]["training_run_id"] == train_id
    assert eval_record["input_model"]["sha256"] == sidecar["model_sha256"]
    assert eval_record["datasets"]["dataset_1"]["effective_rows"]["n"] == len(read_jsonl(dev))
    assert _artifact(client, eval_id, "confusion/dataset_1.json", downloaded) == baseline[str(dev)]["confusion_matrix"]
    assert eval_run.data.metrics["dataset_1/macro_f1"] == baseline[str(dev)]["macro_f1"]


def test_tracked_tfidf_fit_records_loss_and_links_checkpoint(store, sample_dir, tmp_path):
    tracking, client = store
    model = tmp_path / "tfidf.joblib"
    config = tmp_path / "tfidf.yaml"
    config.write_text(yaml.safe_dump({"tracking": tracking}), encoding="utf-8")
    _entrypoint("train_tfidf.py")(["--config", str(config), "--mode", "pair",
                                 "--train", str(sample_dir / "nli_train.jsonl"), "--out", str(model)])
    reference = json.loads(model.with_name(f"{model.name}.{MODEL_RUN_RECORD}").read_text(encoding="utf-8"))
    download = tmp_path / "download"
    download.mkdir()
    train_id = reference["run_id"]
    assert _artifact(client, train_id, "training/loss.json", download)["mean_loss"] > 0
    train_run = client.get_run(train_id)
    assert train_run.info.status == "FINISHED"
    assert train_run.data.metrics["train/mean_loss"] > 0
    evaluate = _entrypoint("evaluate.py")
    cli = ["--model", str(model), "--data", str(sample_dir / "nli_dev.jsonl")]
    assert evaluate(["--config", str(config), *cli]) == evaluate(cli)
    [evaluation] = client.search_runs([train_run.info.experiment_id], "tags.`run.kind` = 'evaluate'")
    evaluation_record = _artifact(client, evaluation.info.run_id, "provenance.json", download)
    assert evaluation_record["input_model"]["training_run_id"] == train_id
    model.write_bytes(b"replacement")
    with tracking_run("test", {"tracking": tracking}) as run:
        run.model_input(str(model))
        assert "training_run_id" not in run.record["input_model"]
