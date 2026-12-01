"""Construct relevance pairs and evaluate an inclusive cross-encoder score floor."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import groupby

import numpy as np

from ..labels import REFUTES, SUPPORTS
from ..retrieval.bm25 import BM25Retriever, tokenize

LANGUAGES = ("en", "hi", "hi-Latn")
POLARITIES = (SUPPORTS, REFUTES)


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def fever_pairs(inputs: dict[str, list[dict]], *, seed: int, positives_per_label: int,
                negative_candidates: int, max_donor_token_overlap: float) -> list[dict]:
    """Pair gold evidence with its claim, and retrieve negatives using different donor claims."""
    if positives_per_label < 1 or negative_candidates < 1 or not 0 <= max_donor_token_overlap <= 1:
        raise ValueError("Use positive sample sizes and a donor token overlap between 0 and 1.")
    rng = random.Random(seed)
    result = []
    for language, rows in inputs.items():
        gold: dict[str, set[str]] = defaultdict(set)
        pools: dict[str, dict[tuple[str, str], dict]] = {label: {} for label in POLARITIES}
        for row in rows:
            if (row["label"] not in pools or row.get("lang", "").split("-claim/")[0] != language
                    or row.get("source") not in {"fever", "fever-mt"}
                    or not _key(row["claim"]) or not _key(row["evidence"])):
                continue
            claim_key = _key(row.get("orig_claim") or row["claim"])
            evidence_key = _key(row["evidence"])
            gold[claim_key].add(evidence_key)
            pools[row["label"]].setdefault((claim_key, evidence_key), row)

        n = min(positives_per_label, *(len(pool) for pool in pools.values()))
        if n == 0:
            raise ValueError(f"{language}: need both SUPPORTS and REFUTES FEVER gold evidence")
        selected = [row for pool in pools.values() for row in rng.sample(list(pool.values()), n)]
        rng.shuffle(selected)
        passages = [{"id": str(i), "text": row["evidence"]} for i, row in enumerate(selected)]
        retriever = BM25Retriever(passages)
        hits_by_donor = [retriever.search(row["claim"], k=negative_candidates) for row in selected]
        claim_keys = [_key(row.get("orig_claim") or row["claim"]) for row in selected]
        terms = [set(tokenize(key)) for key in claim_keys]
        for i, row in enumerate(selected):
            base = {"claim_id": row.get("id") or f"{language}-{i}", "claim": row["claim"], "language": language}
            result.append({**base, "passage": row["evidence"], "relevant": True, "evidence_type": row["label"]})
            donors = list(range(len(selected)))
            rng.shuffle(donors)
            for donor in donors:
                union = terms[i] | terms[donor]
                overlap = len(terms[i] & terms[donor]) / len(union) if union else 1.0
                if claim_keys[donor] == claim_keys[i] or overlap > max_donor_token_overlap:
                    continue
                candidates = [passages[int(pid)]["text"] for pid, _ in hits_by_donor[donor]]
                negative = next((text for text in candidates if _key(text) not in gold[claim_keys[i]]), None)
                if negative is not None:
                    result.append({**base, "passage": negative, "relevant": False,
                                   "donor_claim": selected[donor]["claim"]})
                    break
            else:
                raise ValueError(f"{language}: no unrelated retrieved negative for {base['claim_id']}")
    return result


def _scores(tp: int, fp: int, fn: int) -> dict:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def _distribution(scores: list[float]) -> dict:
    if not scores:
        return {"n": 0}
    quantiles = np.quantile(scores, [0, 0.25, 0.5, 0.75, 1]).tolist()
    return {"n": len(scores), **dict(zip(("min", "p25", "median", "p75", "max"), quantiles))}


def tune_floor(rows: list[dict], scores: list[float]) -> dict:
    if len(rows) != len(scores) or not all(math.isfinite(score) for score in scores):
        raise ValueError("Need one finite re-ranker score per pair")
    pairs = list(zip(rows, scores))
    n_positive = sum(row["relevant"] for row in rows)
    if not 0 < n_positive < len(rows):
        raise ValueError("Need both relevant and irrelevant pairs to tune the floor")

    tp = fp = 0
    best = (-1.0, -1.0, -math.inf)
    for threshold, group in groupby(sorted(pairs, key=lambda pair: -pair[1]), key=lambda pair: pair[1]):
        for row, _ in group:
            tp += row["relevant"]
            fp += not row["relevant"]
        metrics = _scores(tp, fp, n_positive - tp)
        best = max(best, (metrics["f1"], metrics["precision"], threshold))

    _, _, threshold = best
    false_positives = sum(not row["relevant"] and score >= threshold for row, score in pairs)
    true_positives = sum(row["relevant"] and score >= threshold for row, score in pairs)
    by_evidence_type = {}
    for label in POLARITIES:
        positives = [score for row, score in pairs if row["relevant"] and row.get("evidence_type") == label]
        retained = sum(score >= threshold for score in positives)
        by_evidence_type[label] = {
            "n": len(positives),
            **(_scores(retained, false_positives, len(positives) - retained) if positives else
               {"precision": None, "recall": None, "f1": None}),
        }
    score_distribution = {
        language: {
            name: _distribution([score for row, score in pairs
                                 if row["language"] == language and row["relevant"] == relevant])
            for name, relevant in (("relevant", True), ("irrelevant", False))
        } for language in LANGUAGES
    }
    return {"threshold": threshold, "n": len(rows),
            **_scores(true_positives, false_positives, n_positive - true_positives),
            "by_evidence_type": by_evidence_type, "score_distribution": score_distribution}
