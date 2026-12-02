"""Optional, private rolling Kaggle backup for the matrix directory."""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .checkpoints import GIB, check_storage_profile, directory_bytes
from .manifest import write_metadata

ARCHIVE = "training-state.tar"


def restore_storage(root: Path, source: Path, *, profile: str | None = None) -> None:
    if root.exists() and any(root.iterdir()):
        if profile is not None:
            check_storage_profile(root, profile)
        print(f"Using existing matrix state in {root}; restore skipped")
        return
    if not source.is_dir():
        raise FileNotFoundError(source)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as work:
        candidate = Path(work) / "restore"
        archive = source / ARCHIVE
        if archive.is_file():
            if shutil.disk_usage(root.parent).free < archive.stat().st_size:
                raise RuntimeError("Insufficient local disk space to restore the Kaggle backup")
            candidate.mkdir()
            with tarfile.open(archive, "r:") as handle:
                handle.extractall(candidate, filter="data")
        else:
            shutil.copytree(source, candidate)
        if profile is not None:
            check_storage_profile(candidate, profile)
        if root.exists():
            root.rmdir()
        candidate.replace(root)


def publish_storage(root: Path, scratch: Path, dataset: str) -> None:
    owner, sep, slug = dataset.partition("/")
    if not sep or not owner or not slug or "/" in slug:
        raise ValueError("Kaggle backup dataset must be an owner/slug for a dedicated private dataset")
    needed = directory_bytes(root) + GIB // 16
    if shutil.disk_usage(scratch).free < needed:
        raise RuntimeError("Insufficient scratch space for the Kaggle state archive")
    with TemporaryDirectory(dir=scratch) as work:
        backup = Path(work)
        write_metadata(backup / "dataset-metadata.json", {"id": dataset, "title": slug})
        with tarfile.open(backup / ARCHIVE, "w") as handle:
            for child in sorted(root.iterdir()):
                handle.add(child, arcname=child.name)
        subprocess.run(["kaggle", "datasets", "version", "-p", str(backup), "--keep-tabular",
                        "--delete-old-versions", "-m", "Rotate VeriFact matrix state"], check=True)
