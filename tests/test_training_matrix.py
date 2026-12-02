import json
import runpy
import shutil
from pathlib import Path

import pytest
import yaml

from verifact.io import read_jsonl, write_jsonl
from verifact.labels import NEI, REFUTES, SUPPORTS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(tmp_path):
    labels = [SUPPORTS, REFUTES, SUPPORTS, REFUTES, NEI]
    english = [{"id": f"fever-train-{i}", "claim": f"Original English claim {i}", "evidence": f"Evidence {i}",
                "source": "fever", "lang": "en", "label": label} for i, label in enumerate(labels)]
    hindi = [{**row, "id": f"{row['id']}-mt-hi", "orig_claim": row["claim"], "claim": f"हिंदी दावा {i}",
              "lang": "hi", "evidence": "हिंदी साक्ष्य", "source": "fever-mt"} for i, row in enumerate(english)]
    rows = {
        "fever_train": english, "fever_dev": [{**r, "claim": f"Held out FEVER {i}"} for i, r in enumerate(english)],
        "hindi_train": hindi[:2] + english[-1:], "hindi_dev": [hindi[2]], "hindi_test": [hindi[3]],
    }
    paths = {}
    for role, values in rows.items():
        path = tmp_path / f"{role}.jsonl"
        write_jsonl(values, path)
        paths[role] = path.as_posix()
    for role in ("xfact_test", "xfact_ood"):
        path = tmp_path / f"{role}.tsv"
        path.write_text("language\tlabel\tclaim\tevidence_1\n"
                        "hi\tfalse\tHindi fact check\tHindi evidence\n"
                        "en\ttrue\tIndependent fact check\tEnglish evidence\n", encoding="utf-8")
        paths[role] = path.as_posix()
    return paths


def test_split_audit_excludes_originals_and_matches_control(inputs, tmp_path):
    from verifact.experiments.training_data import prepare_splits

    audit = prepare_splits(inputs, tmp_path / "output", None, 42)
    assert audit["excluded"] == 2
    assert audit["raw_fever_rows_matching_hindi_test_originals"] == 1
    rows = {key: read_jsonl(value["path"]) for key, value in audit["files"].items()}
    assert [row["id"] for row in rows["stage1"]] == ["fever-train-0", "fever-train-1", "fever-train-4"]
    assert rows["control"] == rows["stage1"]
    assert rows["hindi"][-1] == rows["control"][-1]
    leaked = read_jsonl(inputs["hindi_test"])
    write_jsonl(rows["hindi"] + leaked, inputs["hindi_train"])
    with pytest.raises(ValueError, match="Overlap check failed"):
        prepare_splits(inputs, tmp_path / "output", None, 42)


def _tiny_matrix_config(inputs, tiny_model_dir, tmp_path):
    root = tmp_path / "matrix"
    child_path = tmp_path / "continuation.yaml"
    child = {"task": {"type": "pair"}, "model": {"max_length": 64},
             "train": {"epochs": 1, "batch_size": 2, "grad_accum": 1, "eval_batch_size": 2,
                       "fp16": False, "checkpoint_steps": 1, "final_fp16": True}}
    child_path.write_text(yaml.safe_dump(child), encoding="utf-8")
    config = {
        **child, "model": {**child["model"], "name": tiny_model_dir.as_posix()},
        "tracking": {"enabled": True, "experiment": "offline-matrix"},
        "matrix": {"root": root.as_posix(), "scratch": (tmp_path / "scratch").as_posix(),
                   "seeds": [42, 13, 2026], "profiles": {"full": None, "fallback-100k": 100000},
                   "sample_seed": 42, "hindi_config": child_path.as_posix(), "control_config": child_path.as_posix(),
                   "checkpoint_gib": 0.001, "final_model_gib": 0.001, "reserve_gib": 0,
                   "evaluation_batch_size": 2, "inputs": inputs},
    }
    return config, root


def test_matrix_tiny_models_track_evaluate_skip_and_report(inputs, tiny_model_dir, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from verifact.experiments import training_matrix

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    entry = runpy.run_path(str(ROOT / "scripts" / "run_training_matrix.py"))["main"]
    config, root = _tiny_matrix_config(inputs, tiny_model_dir, tmp_path)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    argv = ["--config", str(cfg), "--through-seed", "42"]
    scores = entry(argv)
    assert list(scores) == [42]
    assert list(scores[42]) == ["stage1", "hindi", "control"]
    assert len(scores[42]["stage1"]) == 7
    profile = root / "full"
    report = (profile / "RESULTS.md").read_text(encoding="utf-8")
    assert "Completed seeds: 42." in report and "Paired Δ" in report
    assert not (root / "active").exists()
    assert not (profile / "seed-13").exists()
    assert not list(root.rglob("optimizer.pt"))

    client = mlflow.MlflowClient(tracking_uri=(root / "mlruns").as_uri())
    exp_id = client.get_experiment_by_name("offline-matrix").experiment_id
    runs = client.search_runs([exp_id])
    assert len(runs) == 6 and all(run.info.status == "FINISHED" for run in runs)
    child_runs = [json.loads((profile / "seed-42" / stage / "trained.json").read_text())["run_id"]
                  for stage in ("hindi", "control")]
    steps = [[metric.step for metric in client.get_metric_history(run_id, "checkpoint/step")]
             for run_id in child_runs]
    assert steps[0] == steps[1] and steps[0]
    model_origins = [json.loads(Path(client.download_artifacts(run_id, "provenance.json")).read_text(encoding="utf-8"))
                     for run_id in child_runs]
    assert model_origins[0]["input_model"]["sha256"] == model_origins[1]["input_model"]["sha256"]

    def unexpected(*args, **kwargs):
        pytest.fail("Completed matrix work should be skipped")

    monkeypatch.setattr(training_matrix, "train", unexpected)
    monkeypatch.setattr(training_matrix, "Verifier", unexpected)
    assert entry(argv) == scores
    assert len(client.search_runs([exp_id])) == 6


def test_smoke_pauses_restores_and_finishes_in_separate_state(inputs, tiny_model_dir, tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    from verifact.experiments import kaggle_storage

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    config, root = _tiny_matrix_config(inputs, tiny_model_dir, tmp_path)
    matrix = config["matrix"]
    matrix["profiles"]["smoke"] = 5
    matrix["smoke"] = {"seed": 42, "stage1_steps": 4, "continuation_steps": 2,
                       "checkpoint_step": 2, "evaluation_limit": 1}
    matrix["kaggle_backup_dataset"] = "owner/verifact"
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    backup = tmp_path / "fake-kaggle"
    state = root.with_name("matrix-smoke")

    def publish(path, scratch, dataset):
        assert path == state and dataset == "owner/verifact-smoke"
        shutil.copytree(path, backup, dirs_exist_ok=True)

    monkeypatch.setattr(kaggle_storage, "publish_storage", publish)
    entry = runpy.run_path(str(ROOT / "scripts" / "run_training_matrix.py"))["main"]
    argv = ["--config", str(cfg), "--profile", "smoke"]
    assert entry(argv) == {}
    checkpoint = backup / "active" / "checkpoint-2"
    assert (checkpoint / "complete.json").is_file()
    assert not (backup / "smoke" / "seed-42" / "stage1" / "trained.json").exists()
    assert "Smoke checkpoint 2 saved. Rerun to resume." in capsys.readouterr().out

    shutil.rmtree(state)
    result = entry([*argv, "--set", f"matrix.restore_from={backup.as_posix()}"])
    assert list(result) == [42]
    assert set(result[42]) == {"stage1", "hindi", "control"}
    assert "Resuming from checkpoint-2" in capsys.readouterr().out
    assert not (state / "active").exists()
    assert not root.exists()
    audit = json.loads((state / "smoke" / "split_audit.json").read_text(encoding="utf-8"))
    assert audit["files"]["fever_dev"]["rows"] == 1
    client = mlflow.MlflowClient(tracking_uri=(state / "mlruns").as_uri())
    exp_id = client.get_experiment_by_name("offline-matrix").experiment_id
    runs = client.search_runs([exp_id])
    assert len(runs) == 7
    assert sum(run.data.tags.get("matrix.attempt") == "paused" for run in runs) == 1
    for stage, steps in (("stage1", 4), ("hindi", 2), ("control", 2)):
        record = state / "smoke" / "seed-42" / stage / "trained.json"
        run_id = json.loads(record.read_text(encoding="utf-8"))["run_id"]
        args = Path(client.download_artifacts(run_id, "training/arguments.json"))
        assert json.loads(args.read_text(encoding="utf-8"))["max_steps"] == steps


def test_matrix_order_partial_report_and_paired_stats(tiny_model_dir, tmp_path, monkeypatch):
    from verifact.experiments import training_matrix

    root = tmp_path / "matrix"
    jobs = []
    evals = []

    def train_job(cfg, job, identity, *args):
        jobs.append((cfg["train"]["seed"], job.name))
        if cfg["train"]["seed"] == 13:
            partial = (root / "full" / "RESULTS.md").read_text(encoding="utf-8")
            assert "Completed seeds: 42." in partial
        return {"identity": identity}

    def evaluate_job(job, *args):
        evals.append((int(job.parent.name.split("-")[1]), job.name))
        score = {"stage1": 0.5, "hindi": 0.7, "control": 0.6}[job.name]
        return {"example/3-way": {"macro_f1": score}}

    monkeypatch.setattr(training_matrix, "train_job", train_job)
    monkeypatch.setattr(training_matrix, "evaluate_job", evaluate_job)
    base = {"task": {"type": "pair"}, "model": {"name": tiny_model_dir.as_posix()}, "train": {"epochs": 2}}
    config = {**base, "tracking": {"enabled": True}, "matrix": {
        "root": root.as_posix(), "scratch": (tmp_path / "scratch").as_posix(),
        "seeds": [42, 13, 2026], "evaluation_batch_size": 2,
    }}
    files = {name: {"path": name, "sha256": name, "rows": 100}
             for name in (*training_matrix.STAGES, "fever_dev", "hindi_dev")}
    audit = {"files": files, "excluded": 0, "input_sha256": {}}
    result = training_matrix.run_matrix(config, base, base, audit, "full", None)
    expected = [(seed, stage) for seed in (42, 13, 2026) for stage in ("stage1", "hindi", "control")]
    assert list(result) == [42, 13, 2026]
    assert jobs == evals == expected
    report = root / "full" / "RESULTS.md"
    final = report.read_text(encoding="utf-8")
    assert "0.1000 ± 0.0000" in final
    training_matrix.run_matrix(config, base, base, audit, "full", 42)
    assert report.read_text(encoding="utf-8") == final
