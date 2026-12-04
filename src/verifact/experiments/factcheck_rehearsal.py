"""Stage 3b: a rehearsal training mix that keeps all three NLI labels.

Stage 3 continued the Task 1.2 models on 2-label data only (SUPPORTS and
REFUTES), and they forgot NOT ENOUGH INFO: FEVER dev NEI recall fell from
0.857 to 0.389. Stage 3b trains on a mix instead:

- the fact-check train split (SUPPORTS and REFUTES);
- FEVER train rows with all three labels (rehearsal of the original task),
  with extra FEVER NEI rows so NEI is about a quarter of the mix;
- Hindi stage-2 rows (rehearsal of the Task 1.2 Hindi skill).

The matched control is the same mix with the fact-check share replaced by
extra FEVER rows with the same labels, so the two arms differ only in where
those rows come from.

NEI fact-check pairs (a claim with a passage from a different, unrelated
article of the same split; half random, half BM25 ranks 5-20; screened
neutral >= 0.9 by an independent NLI model) were first planned for training
too. They were dropped from training and dev on 2026-12-04: their overlap
with the claim (mean 0.117) was far below SUPPORTS/REFUTES (0.737), and an
overlap-only model found 91-97% of them, so they would teach "low overlap
means NEI" and push low-overlap REFUTES towards NEI. They are still built
for test_time (test_time_3way), reported but not a meaningful test.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from ..io import read_jsonl
from ..labels import NEI, NLI_LABELS, REFUTES, SUPPORTS
from .factcheck_nli import claim_overlap, overlap_features
from .manifest import fingerprint_path
from .training_data import check_overlap, claim_keys

NEI_SOURCE = "google-factcheck-nei"
ARM_FILES = {"factcheck": "train_factcheck.jsonl", "control": "train_control.jsonl"}
NEI_SPLITS = ("test_time",)  # NEI pairs are evaluation-only (see the module docstring)
OUTPUT_FILES = (*ARM_FILES.values(), "dev.jsonl", *(f"nei_{split}.jsonl" for split in NEI_SPLITS))


def passage_hash(text: str) -> str:
    """Hash of the passage with case and spacing normalised, so reposted copies match."""
    return hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).hexdigest()


def article_key(row: dict) -> str:
    return row.get("canonical_article_url") or row.get("url") or row["id"]


def _pools(rows: list[dict], blocked: set[str], min_pool: int) -> dict[str, list[dict]]:
    """Unique passages per language, without any passage that also occurs outside this split.

    A passage can appear in several articles of the split (publishers repost
    text), so each passage keeps every article it appears in.
    """
    pools: dict[str, dict[str, dict]] = {}
    for row in sorted(rows, key=lambda row: row["id"]):
        digest = passage_hash(row["evidence"])
        if digest in blocked:
            continue
        passage = pools.setdefault(row["lang"], {}).setdefault(digest, {
            "id": digest, "text": row["evidence"], "articles": set(), "row_id": row["id"]})
        passage["articles"].add(article_key(row))
    return {lang: list(passages.values()) for lang, passages in pools.items() if len(passages) >= min_pool}


def _candidate(claim: dict, passage: dict, method: str, rank: int | None, split: str, stopwords: set[str]) -> dict:
    row = {"claim": claim["claim"], "evidence": passage["text"]}
    digest = hashlib.sha256(f"{claim['id']}|{passage['id']}".encode()).hexdigest()[:16]
    return {
        "id": f"nei-{split}-{method}-{digest}", "claim": claim["claim"], "evidence": passage["text"],
        "label": NEI, "lang": claim["lang"], "source": NEI_SOURCE, "split": split,
        "publisher_domain": claim.get("publisher_domain"), "review_date": claim.get("review_date"),
        "claim_row_id": claim["id"], "claim_label": claim["label"], "claim_article": article_key(claim),
        "evidence_row_id": passage["row_id"], "evidence_articles": sorted(passage["articles"]),
        "evidence_hash": passage["id"], "nei_method": method, "bm25_rank": rank,
        "claim_overlap": round(claim_overlap(row, stopwords), 4),
    }


def nei_candidates(claims: list[dict], pools: dict[str, list[dict]], method: str, split: str,
                   settings: dict, stopwords: set[str], rng: random.Random) -> list[dict]:
    """Up to ``candidates_per_claim`` passages per claim: random unrelated ones, or BM25 neighbours at ranks 5-20.

    Several candidates per claim keep the strict neutral screen affordable:
    the independent NLI model calls only about a quarter to a third of
    unrelated pairs neutral at 0.9 (it often reads them as contradictions).

    BM25 ranks count only passages from other articles; the claim's own
    article would otherwise fill the top ranks. The overlap cap applies to
    the random half only: BM25 neighbours share words by design.
    """
    from ..retrieval.bm25 import BM25Retriever

    low, high = settings["bm25_ranks"]
    cap = settings.get("random_max_overlap")
    per_claim = settings.get("candidates_per_claim", 1)
    indexes = {}
    result = []
    for claim in claims:
        pool = pools.get(claim["lang"])
        if not pool:
            continue
        own = article_key(claim)
        if method == "random":
            chosen = set()
            for _ in range(settings.get("random_tries", 50) * per_claim):
                passage = rng.choice(pool)
                if own in passage["articles"] or passage["id"] in chosen:
                    continue
                candidate = _candidate(claim, passage, method, None, split, stopwords)
                if cap is None or candidate["claim_overlap"] < cap:
                    result.append(candidate)
                    chosen.add(passage["id"])
                    if len(chosen) == per_claim:
                        break
        elif method == "bm25":
            if claim["lang"] not in indexes:
                indexes[claim["lang"]] = (BM25Retriever(pool), {passage["id"]: passage for passage in pool})
            index, by_id = indexes[claim["lang"]]
            ranked = [by_id[pid] for pid, _ in index.search(claim["claim"], k=high + settings.get("bm25_slack", 40))]
            ranked = [passage for passage in ranked if own not in passage["articles"]][low - 1:high]
            for choice in sorted(rng.sample(range(len(ranked)), min(per_claim, len(ranked)))):
                result.append(_candidate(claim, ranked[choice], method, low + choice, split, stopwords))
        else:
            raise ValueError(f"Unknown NEI method: {method}")
    return result


def build_nei_pairs(rows: list[dict], split: str, count: int, blocked: set[str], scorer, settings: dict,
                    stopwords: set[str], seed: int) -> tuple[list[dict], dict]:
    """``count`` NEI pairs for one split, half random and half BM25, all screened as neutral.

    Claims are drawn in rounds until each half is full; every claim and every
    passage is used at most once, so no single passage teaches "this text
    means NEI".
    """
    rng = random.Random(f"{seed}-{split}")
    pools = _pools(rows, blocked, settings.get("min_pool", 25))
    claims = [row for row in sorted(rows, key=lambda row: row["id"]) if row["lang"] in pools]
    rng.shuffle(claims)
    targets = {"random": count // 2, "bm25": count - count // 2}
    selected = {method: [] for method in targets}
    used_claims, used_passages = set(), set()
    stats = {method: {"candidates": 0, "neutral": 0} for method in targets}
    chunk = max(1, math.ceil(max(targets.values()) * settings.get("oversample", 2.5)))
    cursor = 0
    while cursor < len(claims) and any(len(selected[m]) < targets[m] for m in targets):
        for method in targets:
            if len(selected[method]) >= targets[method]:
                continue
            batch = [claim for claim in claims[cursor:cursor + chunk] if claim["id"] not in used_claims]
            candidates = nei_candidates(batch, pools, method, split, settings, stopwords, rng)
            scores = scorer.score([(row["evidence"], row["claim"]) for row in candidates], f"NEI {split} {method}")
            stats[method]["candidates"] += len(candidates)
            for row, score in zip(candidates, scores):
                if score.get("skipped_too_long") or score["neutral"] < settings["neutral_min"]:
                    continue
                stats[method]["neutral"] += 1
                if (len(selected[method]) >= targets[method] or row["claim_row_id"] in used_claims
                        or row["evidence_hash"] in used_passages):
                    continue
                selected[method].append({**row, "nli_scores": {key: round(score[key], 4)
                                                                for key in ("neutral", "entailment", "contradiction")}})
                used_claims.add(row["claim_row_id"])
                used_passages.add(row["evidence_hash"])
            cursor_claims = {claim["id"] for claim in batch}
            used_claims |= cursor_claims  # a claim tried once is not retried with the other method
            cursor += chunk
    pairs = selected["random"] + selected["bm25"]
    if len(pairs) < count:
        raise ValueError(f"Only {len(pairs)} of {count} NEI pairs passed for {split}; raise oversample "
                         f"or lower the count ({stats})")
    return pairs, {"requested": count, "by_method": {m: len(selected[m]) for m in targets}, "screen": stats,
                   "languages": dict(Counter(row["lang"] for row in pairs)),
                   "claim_labels": dict(Counter(row["claim_label"] for row in pairs))}


def audit_nei(nei: dict[str, list[dict]], splits: dict[str, list[dict]], external: dict[str, list[dict]]) -> dict:
    """Prove the NEI pairs cannot leak evaluation text into training.

    For every split: claim and passage come from rows of that split, from
    different articles; no NEI passage occurs as evidence (or NEI passage)
    in any other fact-check split; train NEI passages also occur nowhere in
    the external evaluation sets (X-Fact, FEVER dev, Hindi test and dev).
    Raises on any violation; returns the counts, which should all be zero.
    """
    split_hashes = {name: {passage_hash(row["evidence"]) for row in rows} for name, rows in splits.items()}
    nei_hashes = {name: {passage_hash(row["evidence"]) for row in rows} for name, rows in nei.items()}
    external_hashes = {passage_hash(row["evidence"]) for rows in external.values() for row in rows
                       if row.get("evidence")}
    ids = {name: {row["id"] for row in rows} for name, rows in splits.items()}
    counts = {}
    for name, rows in nei.items():
        others = set().union(*(hashes for other, hashes in split_hashes.items() if other != name),
                             *(hashes for other, hashes in nei_hashes.items() if other != name))
        counts[name] = {
            "rows": len(rows),
            "claim_outside_split": sum(row["claim_row_id"] not in ids[name] for row in rows),
            "passage_outside_split": sum(row["evidence_row_id"] not in ids[name] for row in rows),
            "same_article": sum(row["claim_article"] in row["evidence_articles"] for row in rows),
            "passage_in_other_split": sum(passage_hash(row["evidence"]) in others for row in rows),
            "passage_in_external_eval": (sum(passage_hash(row["evidence"]) in external_hashes for row in rows)
                                         if name == "train" else None),
            "not_nei": sum(row["label"] != NEI for row in rows),
        }
    bad = {name: {key: value for key, value in values.items() if key != "rows" and value}
           for name, values in counts.items()}
    if any(bad.values()):
        raise ValueError(f"NEI leak audit failed: {bad}")
    return counts


def _eligible(rows: list[dict], forbidden: set[str], keep) -> list[dict]:
    """Rows passing ``keep`` whose claims are not forbidden, one row per claim."""
    seen, result = set(), []
    for row in rows:
        keys = claim_keys(row)
        if keep(row) and keys and not (keys & forbidden) and not (keys & seen):
            result.append(row)
            seen |= keys
    return result


def _take(pool: dict[str, list[dict]], counts: dict[str, int], used: set[str], what: str) -> list[dict]:
    """Take ``counts[label]`` rows per label, skipping claims already used in the mix."""
    taken = []
    for label, count in counts.items():
        rows = [row for row in pool[label] if not (claim_keys(row) & used)][:count]
        if len(rows) < count:
            raise ValueError(f"Only {len(rows)} eligible {label} rows for the {what}")
        for row in rows:
            used |= claim_keys(row)
        taken += rows
    return taken


def build_mix(factcheck_train: list[dict], fever_train: list[dict], hindi_train: list[dict],
              held_out: dict[str, list[dict]], settings: dict) -> tuple[dict, dict]:
    """Both training arms and the FEVER slice of the combined dev set.

    The fact-check slot (fact-check train + ``extra_fever_nei`` FEVER NEI rows,
    which took the place of the dropped NEI fact-check pairs) is
    ``shares["factcheck"]`` of the total, which fixes the total. The FEVER
    share is label-balanced, so NEI and REFUTES are rehearsed more than
    FEVER's own mix (50% SUPPORTS) would. The extra NEI rows are shared by
    both arms, like the rest of the FEVER and Hindi rows.
    Hindi rows keep their natural mix; only Hindi-claim rows are used, since
    the English rows in the Hindi file are FEVER rows. The control replaces
    the fact-check share with unused FEVER rows of the same labels.
    """
    shares = settings["shares"]
    if abs(sum(shares.values()) - 1) > 1e-9:
        raise ValueError("Mix shares must sum to 1")
    rng = random.Random(settings["seed"])
    factcheck = list(factcheck_train)
    extra = settings.get("extra_fever_nei", 0)
    total = round((len(factcheck) + extra) / shares["factcheck"])
    n_fever = round(total * shares["fever"])
    n_hindi = total - len(factcheck) - extra - n_fever
    forbidden = {key for rows in held_out.values() for row in rows for key in claim_keys(row)}
    forbidden |= {key for row in factcheck for key in claim_keys(row)}

    fever = _eligible(fever_train, forbidden, lambda row: row["source"] == "fever" and row["lang"] == "en"
                      and row["id"].startswith("fever-train-"))
    rng.shuffle(fever)
    hindi = _eligible(hindi_train, forbidden, lambda row: row["lang"] != "en")
    rng.shuffle(hindi)
    used: set[str] = set()
    hindi_rows = hindi[:n_hindi]
    if len(hindi_rows) < n_hindi:
        raise ValueError(f"Only {len(hindi_rows)} Hindi rows for {n_hindi} requested")
    for row in hindi_rows:
        used |= claim_keys(row)  # Hindi rows translate FEVER claims: keep their originals out of the FEVER rows
    pool = {label: [row for row in fever if row["label"] == label] for label in NLI_LABELS}
    balanced = {label: n_fever // 3 + (index < n_fever % 3) for index, label in enumerate(NLI_LABELS)}
    fever_rows = _take(pool, balanced, used, "FEVER rehearsal share")
    extra_nei = _take(pool, {NEI: extra}, used, "extra FEVER NEI rows") if extra else []
    replacement = _take(pool, dict(Counter(row["label"] for row in factcheck)), used, "control's FEVER rows")
    dev_counts = {label: settings["fever_dev_rows"] // 3 + (index < settings["fever_dev_rows"] % 3)
                  for index, label in enumerate(NLI_LABELS)}
    fever_dev = _take(pool, dev_counts, used, "FEVER dev slice")

    shared = fever_rows + extra_nei + hindi_rows
    arms = {"factcheck": factcheck + shared, "control": replacement + shared}
    for name, rows in arms.items():
        random.Random(f"{settings['seed']}-{name}").shuffle(rows)
        check_overlap(rows, {**held_out, "fever_dev_slice": fever_dev})
    stats = {"total": total, "parts": {"factcheck": len(factcheck), "fever": len(fever_rows),
                                       "fever_extra_nei": len(extra_nei), "hindi": len(hindi_rows)},
             "labels": {name: dict(Counter(row["label"] for row in rows)) for name, rows in arms.items()},
             "hindi_languages": dict(Counter(row["lang"] for row in hindi_rows)),
             "control_replacement": dict(Counter(row["label"] for row in replacement)),
             "fever_dev_slice": dict(Counter(row["label"] for row in fever_dev))}
    if stats["labels"]["factcheck"] != stats["labels"]["control"]:
        raise ValueError("The control must match the Stage 3b label counts")
    return {"arms": arms, "fever_dev": fever_dev}, stats


def mix_part(row: dict) -> str:
    if row["source"] in {"google-factcheck", NEI_SOURCE}:
        return "factcheck"
    return "hindi" if row["lang"] != "en" else "fever"


def overlap_distribution(rows: list[dict], stopwords: set[str]) -> dict:
    """Mean and deciles of claim-evidence overlap per label."""
    result = {}
    for label in NLI_LABELS:
        values = [claim_overlap(row, stopwords) for row in rows if row["label"] == label]
        if not values:
            continue
        deciles = statistics.quantiles(values, n=10, method="inclusive") if len(values) > 1 else values * 9
        result[label] = {"n": len(values), "mean": round(statistics.mean(values), 4),
                         "deciles": [round(value, 4) for value in deciles]}
    return result


def _scores(gold: list[str], predicted) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score

    labels = [label for label in NLI_LABELS if label in set(gold)]
    counts = Counter(gold)
    return {"n": len(gold), "labels": dict(counts),
            "majority_rate": max(counts.values()) / len(gold),
            "accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
            "macro_f1": f1_score(gold, predicted, labels=labels, average="macro", zero_division=0),
            "recall": dict(zip(labels, recall_score(gold, predicted, labels=labels, average=None, zero_division=0))),
            "precision": dict(zip(labels, precision_score(gold, predicted, labels=labels, average=None,
                                                          zero_division=0)))}


def overlap_only_baseline_3way(train: list[dict], tests: dict[str, list[dict]], stopwords: set[str]) -> dict:
    """Logistic regression on overlap features alone, now with NEI.

    If this separates NEI well, the NEI pairs teach "few shared words means
    NEI" rather than "this passage does not address the claim".
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=2000).fit([overlap_features(row, stopwords) for row in train],
                                                   [row["label"] for row in train])
    return {"train_n": len(train), "train_labels": dict(Counter(row["label"] for row in train)),
            **{name: _scores([row["label"] for row in rows],
                             model.predict([overlap_features(row, stopwords) for row in rows]))
               for name, rows in tests.items()}}


def write_report_hashes(target: Path) -> dict:
    return {name: fingerprint_path(target / name)["sha256"] for name in OUTPUT_FILES}


def load_rehearsal(target: Path, report: dict) -> dict[str, list[dict]]:
    """Read the rehearsal files after checking each against the build report."""
    for name, expected in report["files"].items():
        if fingerprint_path(target / name)["sha256"] != expected:
            raise ValueError(f"Rehearsal file {name} changed since it was built and audited")
    return {name: read_jsonl(target / name) for name in OUTPUT_FILES}
