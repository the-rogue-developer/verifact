"""Content fingerprints for files, model bundles and ordered data splits."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_metadata(path: Path, value: dict) -> None:
    """Replace a manifest or run record only after its new contents are complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint_rows(rows: list[dict]) -> dict:
    """Hash the ordered row selection without storing any row in the metadata."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(_json_bytes(row) + b"\n")
    return {"n": len(rows), "sha256": digest.hexdigest()}


def _ignored(name: str) -> bool:
    name = name.casefold()
    return name == ".git" or name == ".env" or (name.startswith(".env.") and name != ".env.example")


def _file_entry(path: Path, relative_name: str) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"path": relative_name, "size_bytes": size, "sha256": digest.hexdigest()}


def _raise_walk_error(error: OSError) -> None:
    raise error


def fingerprint_path(path: str | Path, *, exclude: str | None = None) -> dict:
    """Hash file bytes or the sorted directory inventory, including relative names."""
    root = Path(path)
    if root.is_symlink() or _ignored(root.name):
        raise ValueError(f"Unsupported manifest input: {root}")
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        entry = _file_entry(root, root.name)
        return {"sha256": entry["sha256"], "files": [entry]}
    if not root.is_dir():
        raise ValueError(f"Expected a file or directory: {root}")

    entries = []
    for directory, subdirs, files in os.walk(root, onerror=_raise_walk_error):
        folder = Path(directory)
        subdirs[:] = [name for name in subdirs if not _ignored(name)]
        for name in subdirs:
            if (folder / name).is_symlink():
                raise ValueError(f"Expected a regular directory: {folder / name}")
        for name in files:
            file = folder / name
            relative = file.relative_to(root).as_posix()
            if not _ignored(name) and relative != exclude:
                entries.append(_file_entry(file, relative))
    entries.sort(key=lambda entry: entry["path"])
    return {"sha256": hashlib.sha256(_json_bytes(entries)).hexdigest(), "files": entries}
