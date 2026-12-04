"""Evaluate how strongly predictions depend on verdict words and matched evidence."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from ..eval.metrics import classification_metrics, decide
from ..labels import REFUTES, SUPPORTS

# Python's word class omits Devanagari vowel and nasal marks.
_WORD_CHAR = r"\w\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963"


def verdict_pattern(words: list[str]) -> re.Pattern:
    if not words or any(not isinstance(word, str) or not word.strip() for word in words):
        raise ValueError("Provide nonempty evidence verdict words")
    terms = "|".join(re.escape(word) for word in sorted(set(words), key=lambda word: (-len(word), word)))
    return re.compile(rf"(?<![{_WORD_CHAR}])(?:{terms})(?![{_WORD_CHAR}])", re.IGNORECASE)


def shuffled_evidence(rows: list[dict], seed: int) -> list[str]:
    """Deterministically rotate by language, avoiding self-pairs where possible."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    result = [row["evidence"] for row in rows]
    for index, row in enumerate(rows):
        groups[row["lang"]].append(index)
    for _, positions in sorted(groups.items()):
        # Keep duplicates adjacent. Rotating by the largest block swaps every
        # row when possible, and otherwise minimizes unchanged examples.
        ranks = sorted({result[index] for index in positions})
        rng.shuffle(ranks)
        rank = {evidence: index for index, evidence in enumerate(ranks)}
        positions.sort(key=lambda index: rank[result[index]])
        old = [result[index] for index in positions]
        shift = max(Counter(old).values())
        for index, evidence in zip(positions, old[shift:] + old[:shift]):
            result[index] = evidence
    return result


def bucket_metrics(rows: list[dict], predictions: list[str], buckets: list[str]) -> dict:
    """Accuracy and per-label recall inside each bucket (e.g. low/mid/high claim-evidence overlap).

    Macro-F1 is left out on purpose: a bucket can hold a single gold label
    (fact-check SUPPORTS never have low overlap), where it is meaningless.
    """
    result = {}
    for bucket in dict.fromkeys(buckets):
        members = [index for index, name in enumerate(buckets) if name == bucket]
        gold = Counter(rows[index]["label"] for index in members)
        hits = Counter(rows[index]["label"] for index in members if predictions[index] == rows[index]["label"])
        result[bucket] = {"n": len(members), "label_counts": dict(gold),
                          "accuracy": sum(hits.values()) / len(members),
                          "recall": {label: hits[label] / count for label, count in gold.items()}}
    return result


def score_evidence(verifier, rows: list[dict], *, two_way: bool, diagnostic: dict | None = None,
                   buckets: list[str] | None = None) -> dict:
    if not rows:
        raise ValueError("Evaluation requires nonempty rows")
    labels = [SUPPORTS, REFUTES] if two_way else sorted({row["label"] for row in rows})
    gold = [row["label"] for row in rows]
    claims = [row["claim"] for row in rows]
    evidence = [row["evidence"] for row in rows]
    if buckets is not None and len(buckets) != len(rows):
        raise ValueError("Provide one bucket per row")
    if two_way and (not set(gold) <= set(labels) or not set(labels) <= set(verifier.labels)):
        raise ValueError("Two-way evaluation requires SUPPORTS and REFUTES labels")

    variants = {"original": evidence}
    if diagnostic:
        pattern = verdict_pattern(diagnostic["verdict_words"])
        mask = getattr(verifier.tokenizer, "mask_token", None) or diagnostic["fallback_mask_token"]
        variants["masked_verdicts"] = [pattern.sub(lambda _: mask, text) for text in evidence]
        variants["shuffled_evidence"] = shuffled_evidence(rows, diagnostic["shuffle_seed"])

    results = {}
    original = {}
    for name, texts in variants.items():
        probabilities = verifier.predict(claims, texts)
        if len(probabilities) != len(rows):
            raise ValueError("Unexpected number of verifier predictions")
        predictions = decide(probabilities, two_way)
        metrics = classification_metrics(gold, predictions, labels)
        metrics["prediction_counts"] = dict(Counter(predictions))
        if name == "original":
            original = metrics
            if buckets is not None:
                metrics["by_bucket"] = bucket_metrics(rows, predictions, buckets)
        changes = Counter(row["lang"] for row, old, new in zip(rows, evidence, texts) if old != new)
        metrics["changed_evidence_rows"] = sum(changes.values())
        metrics["changed_by_language"] = dict(changes)
        metrics["macro_f1_drop"] = original["macro_f1"] - metrics["macro_f1"]
        metrics["accuracy_drop"] = original["accuracy"] - metrics["accuracy"]
        results[name] = metrics
    return results
