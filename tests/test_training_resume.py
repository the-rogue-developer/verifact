from pathlib import Path
import shutil

import pytest
import torch
from safetensors import safe_open

from verifact.experiments.checkpoints import CheckpointStore, check_disk
from verifact.experiments import kaggle_storage
from verifact.models.train_classifier import train


def test_tiny_trainer_resumes_after_interruption(tiny_model_dir, sample_dir, tmp_path):
    cfg = {
        "task": {"type": "pair"}, "model": {"name": str(tiny_model_dir), "max_length": 64},
        "data": {"train": str(sample_dir / "nli_train.jsonl"), "dev": str(sample_dir / "nli_dev.jsonl"),
                 "max_train": 8},
        "train": {"epochs": 1, "batch_size": 2, "fp16": False, "checkpoint_steps": 1, "final_fp16": True},
        "output_dir": str(tmp_path / "first"),
    }

    def interrupt():
        raise InterruptedError("simulated disconnect")

    storage = tmp_path / "active"
    with pytest.raises(InterruptedError):
        train(cfg, checkpoints=CheckpointStore(storage, "job", amp=False, publish=interrupt))
    first = storage / "checkpoint-1"
    assert (first / "optimizer.pt").is_file()
    assert (first / "scheduler.pt").is_file()
    assert (first / "rng_state.pth").is_file()
    assert (first / "complete.json").is_file()

    cfg["output_dir"] = str(tmp_path / "resumed")
    resumed = CheckpointStore(storage, "job", amp=False)
    train(cfg, checkpoints=resumed)
    assert {p.name for p in storage.glob("checkpoint-*")} == {"checkpoint-3", "checkpoint-4"}
    (storage / "checkpoint-4" / "trainer_state.json").write_text("{}")
    recovered = resumed.restore(tmp_path / "restore")
    assert recovered.name == "checkpoint-3"

    cfg["output_dir"] = str(tmp_path / "continuous")
    train(cfg, checkpoints=CheckpointStore(tmp_path / "continuous-store", "reference", amp=False))
    with safe_open(str(tmp_path / "resumed" / "best" / "model.safetensors"), framework="pt") as result, \
            safe_open(str(tmp_path / "continuous" / "best" / "model.safetensors"), framework="pt") as reference:
        for key in result.keys():
            assert result.get_tensor(key).dtype == torch.float16
            assert torch.equal(result.get_tensor(key), reference.get_tensor(key))
    resumed.clear()
    assert not storage.exists()


def test_disk_preflight_respects_budget(tmp_path):
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        check_disk(tmp_path / "store", tmp_path / "scratch",
                   {"checkpoint_gib": 1, "final_model_gib": 1, "reserve_gib": 0, "storage_budget_gib": 1})


def test_kaggle_archive_round_trip_without_network(tmp_path, monkeypatch):
    src = tmp_path / "source"
    (src / "full").mkdir(parents=True)
    (src / "full" / "summary.json").write_bytes(b"{}")
    backup = tmp_path / "backup"
    backup.mkdir()

    def upload(args, *, check):
        assert check and "--delete-old-versions" in args
        path = Path(args[args.index("-p") + 1])
        shutil.copy2(path / kaggle_storage.ARCHIVE, backup)

    monkeypatch.setattr(kaggle_storage.subprocess, "run", upload)
    kaggle_storage.publish_storage(src, tmp_path, "owner/dedicated-state")
    root = tmp_path / "restored"
    root.mkdir()
    kaggle_storage.restore_storage(root, backup, profile="full")
    assert (root / "full" / "summary.json").read_bytes() == b"{}"
    wrong = tmp_path / "smoke"
    with pytest.raises(ValueError, match="separate directories"):
        kaggle_storage.restore_storage(wrong, backup, profile="smoke")
    assert not wrong.exists()


def test_dev_metric_uses_only_labels_present_in_dev():
    # A 3-label model scored on a 2-label dev set must not average in an
    # always-zero NOT ENOUGH INFO F1 (that made Stage 3 report ~0.63 for ~0.95).
    from verifact.labels import NEI, NLI_LABELS, REFUTES, SUPPORTS
    from verifact.models.train_classifier import present_labels

    two_label = [{"label": SUPPORTS}, {"label": REFUTES}]
    assert present_labels(NLI_LABELS, two_label) == [SUPPORTS, REFUTES]
    assert present_labels(NLI_LABELS, two_label + [{"label": NEI}]) == NLI_LABELS
    assert present_labels(NLI_LABELS, []) == NLI_LABELS
