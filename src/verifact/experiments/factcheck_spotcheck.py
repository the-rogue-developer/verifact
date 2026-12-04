"""Human spot check of derived SUPPORTS: export a stratified sample, then score the filled-in sheet."""

from __future__ import annotations

import csv
import math
import random
import re
import unicodedata
from pathlib import Path

from ..labels import SUPPORTS

COLUMNS = ("id", "claim", "evidence", "nli_entailment", "grounded", "note")
# Split only on spaces and punctuation, so Hindi words keep their vowel signs
# (no regex \w, which breaks Devanagari words apart).
_SEPARATORS = re.compile(r"[\s,.;:!?()\[\]{}\"'“”‘’/|–—-]+")


def derived_supports(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["label"] == SUPPORTS and row.get("correction_source")]


def export_spotcheck(rows: list[dict], per_language: dict[str, int], seed: int) -> list[dict]:
    """A random sample of derived SUPPORTS, stratified by language, with the reviewer columns left empty."""
    rng = random.Random(seed)
    sample = []
    for lang, count in per_language.items():
        pool = sorted((row for row in derived_supports(rows) if row["lang"] == lang), key=lambda row: row["id"])
        sample += rng.sample(pool, min(count, len(pool)))
    rng.shuffle(sample)  # mix languages so the reviewer does not judge one block at a time
    return [{"id": row["id"], "claim": row["claim"], "evidence": row["evidence"],
             "nli_entailment": round(row["nli_scores"]["corrected"]["entailment"], 4), "grounded": "", "note": ""}
            for row in sample]


def write_sheet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows Hindi correctly when the file is opened directly.
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval. Unlike the normal approximation it stays inside [0, 1] for small n."""
    if n == 0:
        return (0.0, 1.0)
    rate = successes / n
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def grounded_rate(sheet: list[dict]) -> dict:
    answers = [row["grounded"].strip().casefold() for row in sheet]
    unknown = sorted({answer for answer in answers if answer not in {"yes", "no", ""}})
    if unknown:
        raise ValueError(f"grounded must be yes, no or empty, found: {unknown}")
    labelled = [answer for answer in answers if answer]
    grounded = labelled.count("yes")
    low, high = wilson_interval(grounded, len(labelled))
    return {"labelled": len(labelled), "unlabelled": len(answers) - len(labelled), "grounded": grounded,
            "rate": grounded / len(labelled) if labelled else None, "ci95": [low, high]}


def _digits(token: str) -> str:
    """Normalise Devanagari and other digits to ASCII, so "२०२१" matches "2021"."""
    return "".join(str(unicodedata.digit(char)) for char in token if unicodedata.digit(char, None) is not None)


def anchors(claim: str, stopwords: set[str]) -> tuple[set[str], set[str]]:
    """Numbers and capitalised names in a claim.

    Names are capitalised words after the first word (which is capitalised
    anyway). Hindi has no capitals, so for Hindi claims only numbers count.
    Names must match whole words: the 4-letter stems used for ordinary
    content words would let "Gurdaspur" match "Gurdwara".
    """
    words = [word for word in _SEPARATORS.split(claim) if word]
    numbers = {_digits(word) for word in words if _digits(word)}
    names = {word.casefold() for index, word in enumerate(words)
             if index and word[:1].isupper() and word.casefold() not in stopwords and not _digits(word)}
    return numbers, names


def missing_anchors(row: dict, stopwords: set[str]) -> list[str]:
    numbers, names = anchors(row["claim"], stopwords)
    words = [word for word in _SEPARATORS.split(row["evidence"]) if word]
    evidence_numbers = {_digits(word) for word in words if _digits(word)}
    evidence_words = {word.casefold() for word in words}
    return sorted(numbers - evidence_numbers) + sorted(names - evidence_words)


def stricter_rules(stopwords: set[str], entailment: float) -> dict:
    return {
        f"entailment_at_least_{entailment}": lambda row: row["nli_scores"]["corrected"]["entailment"] >= entailment,
        "names_and_numbers_in_evidence": lambda row: not missing_anchors(row, stopwords),
    }


def rule_effects(rules: dict, splits: dict[str, list[dict]], sheet: list[dict]) -> dict:
    """Rows each rule would remove, and how it would have treated the human-labelled sample."""
    by_id = {row["id"]: row for rows in splits.values() for row in rows}
    labelled = [(by_id[row["id"]], row["grounded"].strip().casefold()) for row in sheet
                if row["grounded"].strip() and row["id"] in by_id]
    effects = {}
    for name, keep in rules.items():
        removed = {split: sum(not keep(row) for row in derived_supports(rows)) for split, rows in splits.items()}
        totals = {split: len(derived_supports(rows)) for split, rows in splits.items()}
        effect = {"removed_derived_supports": removed, "derived_supports": totals}
        if labelled:
            kept = [answer for row, answer in labelled if keep(row)]
            effect.update({
                "ungrounded_removed": sum(answer == "no" for row, answer in labelled if not keep(row)),
                "grounded_removed": sum(answer == "yes" for row, answer in labelled if not keep(row)),
                "grounded_rate_of_kept": kept.count("yes") / len(kept) if kept else None,
            })
        effects[name] = effect
    return effects
