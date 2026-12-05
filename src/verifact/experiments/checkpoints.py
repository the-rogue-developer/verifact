"""Durable Trainer checkpoints and disk accounting for the matrix."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

from .manifest import fingerprint_path, write_metadata

GIB = 1024 ** 3
READY = "complete.json"


class CheckpointPause(Exception):
    """The smoke run saved its checkpoint and is ready for a restart."""


def matrix_locations(root: Path, scratch: Path, dataset: str | None, profile: str) -> tuple[Path, Path, str | None]:
    """Use independent state, scratch, and rolling backup for the smoke profile."""
    if profile == "smoke":
        return root.with_name(f"{root.name}-smoke"), scratch.with_name(f"{scratch.name}-smoke"), (
            f"{dataset}-smoke" if dataset else None)
    return root, scratch, dataset


def check_storage_profile(root: Path, profile: str) -> None:
    if ((profile == "smoke" and any((root / name).exists() for name in ("full", "fallback-100k")))
            or (profile != "smoke" and (root / "smoke").exists())):
        raise ValueError("Smoke and production matrix state must use separate directories")


def directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def check_disk(root: Path, scratch: Path, cfg: dict, active_bytes: int = 0,
               *, finished: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    used = directory_bytes(root)
    checkpoint = int(cfg["checkpoint_gib"] * GIB)
    final = int(cfg["final_model_gib"] * GIB)
    reserve = int(cfg["reserve_gib"] * GIB)
    slots = cfg.get("persistent_checkpoint_slots", 2)
    storage_needed = reserve if finished else max(0, slots * checkpoint - active_bytes) + final + reserve
    scratch_needed = 0 if finished else 2 * checkpoint + final + reserve
    if cfg.get("kaggle_backup_dataset") and not finished:
        scratch_needed += used + storage_needed
    drive_free = shutil.disk_usage(root).free
    cap = cfg.get("storage_budget_gib")
    storage_free = min(drive_free, max(0, int(cap * GIB) - used)) if cap is not None else drive_free
    scratch_free = shutil.disk_usage(scratch).free
    same_disk = root.stat().st_dev == scratch.stat().st_dev
    print(f"Disk: stored={used/GIB:.2f} GiB, active={active_bytes/GIB:.2f} GiB, "
          f"storage free={storage_free/GIB:.2f} GiB, scratch free={scratch_free/GIB:.2f} GiB; "
          f"estimated next allocation: storage={storage_needed/GIB:.2f} GiB, scratch={scratch_needed/GIB:.2f} GiB"
          f"{' (shared filesystem)' if same_disk else ''}", flush=True)
    if (storage_free < storage_needed or scratch_free < scratch_needed
            or same_disk and scratch_free < storage_needed + scratch_needed):
        raise RuntimeError("Insufficient free disk space for the next matrix run. "
                           "Free space in the configured storage or scratch directory and rerun.")


def _matches(path: Path, identity: str) -> bool:
    try:
        record = json.loads((path / READY).read_text(encoding="utf-8"))
        return (record["identity"] == identity
                and record["sha256"] == fingerprint_path(path, exclude=READY)["sha256"])
    except (OSError, ValueError, KeyError):
        return False


def _step(path: Path) -> int:
    return int(path.name.removeprefix("checkpoint-"))


class CheckpointStore:
    def __init__(self, root: Path, identity: str, *, amp: bool,
                 publish: Callable[[], None] | None = None, begin: bool = True):
        self.root = root
        self.identity = identity
        self.amp = amp
        self.publish = publish
        self.partial = root / ".incoming"
        active = root / "run.json"
        if active.is_file():
            if json.loads(active.read_text(encoding="utf-8"))["identity"] != identity:
                raise RuntimeError(f"{root} belongs to a different unfinished run. Resume that run first.")
        elif begin:
            write_metadata(active, {"identity": identity})

    def _directories(self) -> list[Path]:
        candidates = [p for p in self.root.glob("checkpoint-*")
                      if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
        return sorted(candidates, key=_step, reverse=True)

    def _complete(self) -> list[Path]:
        return [path for path in self._directories() if _matches(path, self.identity)]

    def restore(self, local: Path) -> Path | None:
        complete = self._complete()
        if not complete:
            if any((path / READY).exists() for path in self._directories()):
                raise RuntimeError("No valid saved checkpoint remains for this run")
            return None
        latest = complete[0]
        destination = local / latest.name
        shutil.copytree(latest, destination, ignore=shutil.ignore_patterns(READY))
        print(f"Resuming from {latest.name}", flush=True)
        return destination

    def save(self, local: Path, *, publish: bool = True) -> None:
        required = {"optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"}
        if self.amp:
            required.add("scaler.pt")
        if not all((local / name).is_file() for name in required) or not list(local.glob("*.safetensors")):
            raise RuntimeError(f"Incomplete local Trainer checkpoint: {local}")
        latest = next(iter(self._complete()), None)
        if latest and _step(latest) >= _step(local):
            return
        if self.partial.exists():
            shutil.rmtree(self.partial)
        # Retain one previous complete checkpoint throughout the write. This
        # caps the persistent storage at two snapshots even during a copy.
        for old in self._directories():
            if old != latest:
                shutil.rmtree(old)
        source = fingerprint_path(local)
        size = sum(entry["size_bytes"] for entry in source["files"])
        if shutil.disk_usage(self.root).free < size:
            raise RuntimeError(f"Insufficient persistent storage for {local.name} ({size/GIB:.2f} GiB)")
        shutil.copytree(local, self.partial)
        copied = fingerprint_path(self.partial)
        if copied["sha256"] != source["sha256"]:
            raise OSError("Copied checkpoint failed SHA-256 verification")
        write_metadata(self.partial / READY, {"identity": self.identity, "sha256": copied["sha256"]})
        self.partial.replace(self.root / local.name)
        print(f"Saved {local.name}: {directory_bytes(local)/GIB:.2f} GiB; "
              f"active storage={directory_bytes(self.root)/GIB:.2f} GiB", flush=True)
        if publish and self.publish:
            self.publish()

    def clear(self) -> None:
        """Release only this run's persistent optimizer state."""
        active = self.root / "run.json"
        if active.is_file() and json.loads(active.read_text(encoding="utf-8"))["identity"] == self.identity:
            shutil.rmtree(self.root)


def job_identity(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()
