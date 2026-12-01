"""Prepare and audit the fixed data splits for the training matrix."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from ..data.xfact import load_xfact
from ..io import read_jsonl, write_jsonl
from ..labels import NLI_LABELS, REFUTES
from .manifest import fingerprint_path


def claim_key(text: str | None) -> str:
    return " ".join(str(text or "").casefold().split())


def claim_keys(row: dict) -> set[str]:
    return {key for name in ("claim", "orig_claim") if (key := claim_key(row.get(name)))}


def check_overlap(train: list[dict], held_out: dict[str, list[dict]]) -> None:
    """Check the same exact claim/original keys as scripts/check_overlap.py."""
    keys = {key for row in train for key in claim_keys(row)}
    for name, rows in held_out.items():
        n = sum(bool(keys & claim_keys(row)) for row in rows)
        if n:
            raise ValueError(f"Overlap check failed: {n} {name} rows match training claims or originals")


def _sample(rows: list[dict], limit: int | None, seed: int) -> list[dict]:
    if limit is None or len(rows) <= limit:
        return rows
    indices = sorted(random.Random(seed).sample(range(len(rows)), limit))
    return [rows[i] for i in indices]


def prepare_splits(inputs: dict[str, str], target: Path, limit: int | None, sample_seed: int,
                   *, evaluation_limit: int | None = None) -> dict:
    if limit is not None and limit < 1:
        raise ValueError("Training sample limit must be positive")
    if evaluation_limit is not None and evaluation_limit < 1:
        raise ValueError("Evaluation limit must be positive")
    input_files = {role: fingerprint_path(path)["sha256"] for role, path in inputs.items()}
    english = read_jsonl(inputs["fever_train"])
    fever_dev = read_jsonl(inputs["fever_dev"])
    hindi_train = read_jsonl(inputs["hindi_train"])
    hindi_dev = read_jsonl(inputs["hindi_dev"])
    hindi_test = read_jsonl(inputs["hindi_test"])
    xfact_test = load_xfact(inputs["xfact_test"])
    xfact_ood = load_xfact(inputs["xfact_ood"])
    xfact_hindi = [row for row in xfact_test if row["lang"] == "hi"]
    held_out = {"fever_dev": fever_dev, "hindi_dev": hindi_dev, "hindi_test": hindi_test,
                "xfact_test": xfact_test, "xfact_ood": xfact_ood, "xfact_hindi": xfact_hindi}
    for name, rows in {"fever_train": english, "hindi_train": hindi_train, **held_out}.items():
        if not rows or any(row["label"] not in NLI_LABELS or not claim_keys(row) for row in rows):
            raise ValueError(f"{name} is empty or contains invalid NLI rows")
    if any(row["label"] != REFUTES for row in xfact_hindi):
        raise ValueError("The X-Fact Hindi diagnostic requires the reference REFUTES-only test slice")
    if any(row["source"] != "fever" or row["lang"] != "en"
           or not row["id"].startswith("fever-train-") for row in english):
        raise ValueError("Stage 1 requires English FEVER train rows")

    raw_originals = {row["id"]: row for row in fever_dev + english if row.get("id")}

    def ensure_original(row):
        if (row["source"] != "fever-mt" or not row.get("lang", "").startswith("hi")
                or not claim_key(row["claim"])):
            raise ValueError("Hindi rows must be translated FEVER with a nonempty Hindi claim")
        source_id = row.get("id", "").split("-mt-", 1)[0]
        original = raw_originals.get(source_id)
        if original is not None:
            if (original["label"] != row["label"] or row.get("orig_claim")
                    and claim_key(original["claim"]) != claim_key(row["orig_claim"])):
                raise ValueError(f"Invalid original claim or label for {row.get('id')}")
            if not row.get("orig_claim"):
                row["orig_claim"] = original["claim"]
        if not claim_key(row.get("orig_claim")):
            raise ValueError("Translated splits need orig_claim or an identifiable original FEVER row ID")

    for row in hindi_dev + hindi_test:
        ensure_original(row)
    for row in hindi_train:
        if row["source"] != "fever":
            ensure_original(row)
    check_overlap(hindi_dev, {"hindi_test": hindi_test})
    check_overlap(hindi_train, held_out)

    held_keys = {key for rows in held_out.values() for row in rows for key in claim_keys(row)}
    eligible = [row for row in english if not (claim_keys(row) & held_keys)]
    by_id = {row["id"]: row for row in eligible}
    if len(by_id) != len(eligible):
        raise ValueError("Duplicate English FEVER train IDs")
    by_claim = defaultdict(list)
    for row in eligible:
        by_claim[claim_key(row["claim"]), row["label"]].append(row)

    english_control = []
    translated = 0
    for row in hindi_train:
        if row["source"] == "fever":
            if by_id.get(row["id"]) != row:
                raise ValueError("English rehearsal row does not match the eligible FEVER train input")
            english_control.append(row)
            continue
        translated += 1
        source_id = row.get("id", "").split("-mt-", 1)[0]
        original_key = claim_key(row["orig_claim"]), row["label"]
        original = by_id.get(source_id)
        if original is None:
            matches = by_claim[original_key]
            if len(matches) != 1:
                raise ValueError(f"Cannot uniquely match the English original for {row.get('id') or row['claim']}")
            original = matches[0]
        if (claim_key(original["claim"]), original["label"]) != original_key:
            raise ValueError(f"English original claim or label does not match {row.get('id') or row['claim']}")
        english_control.append(original)

    if not translated:
        raise ValueError("Hindi continuation must contain translated FEVER training rows")
    if not eligible:
        raise ValueError("No eligible FEVER training rows after overlap filtering")
    splits = {"stage1": _sample(eligible, limit, sample_seed), "hindi": hindi_train, "control": english_control}
    for rows in splits.values():
        check_overlap(rows, held_out)
    held_out = {name: _sample(rows, evaluation_limit, sample_seed) for name, rows in held_out.items()}
    manifests = {}
    for name, rows in {**splits, **held_out}.items():
        path = target / f"{name}.jsonl"
        write_jsonl(rows, path)
        manifests[name] = {"path": str(path), "rows": len(rows), "sha256": fingerprint_path(path)["sha256"]}

    hindi_test_keys = {claim_key(row["orig_claim"]) for row in hindi_test}
    return {"files": manifests, "input_sha256": input_files, "eligible": len(eligible),
            "excluded": len(english) - len(eligible), "translated_train": translated,
            "raw_fever_rows_matching_hindi_test_originals": sum(claim_key(row["claim"]) in hindi_test_keys
                                                              for row in english)}
