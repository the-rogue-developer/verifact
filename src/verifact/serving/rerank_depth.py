"""Helpers for scripts/measure_rerank_depth.py (M1.5): what a smaller re-rank costs in quality.

A setting is (rerank_depth, reranker_max_length). The baseline is today's (50, 512).
Kept in the package so the counting and the proposal rule are unit-tested.
"""

from __future__ import annotations


def kept_ids(fused_ids: list[str], scores: dict[str, float], depth: int, top_k: int,
             floor: float | None) -> list[str]:
    """The passages a claim keeps as evidence: the cross-encoder scores the best-fused
    ``depth`` candidates, the top ``top_k`` by score are kept if at or above the floor.

    A pair's score does not depend on which other pairs are scored with it (fp32,
    padding masked), so the scores of the full 50 can be cut to any depth."""
    ranked = sorted(fused_ids[:depth], key=lambda pid: -scores[pid])[:top_k]
    return [pid for pid in ranked if floor is None or scores[pid] >= floor]


def relevance_changes(base: dict[str, list[str]], new: dict[str, list[str]],
                      relevant: dict[str, set[str]], labelled: dict[str, set[str]]) -> dict:
    """Per claim id: relevant passages kept at the baseline but not now (lost), the reverse
    (gained), and kept passages nobody labelled (the labelled pairs are the baseline's
    top 5, so a new setting can surface passages with no label)."""
    lost, gained, unlabelled = [], [], []
    for claim_id in base:
        before, after = set(base[claim_id]), set(new[claim_id])
        lost += [f"{claim_id}:{pid}" for pid in sorted((before - after) & relevant[claim_id])]
        gained += [f"{claim_id}:{pid}" for pid in sorted((after - before) & relevant[claim_id])]
        unlabelled += [f"{claim_id}:{pid}" for pid in sorted(after - labelled[claim_id])]
    kept_relevant = sum(len(set(new[c]) & relevant[c]) for c in new)
    return {"relevant_kept": kept_relevant, "lost_relevant": lost, "gained_relevant": gained,
            "unlabelled_kept": unlabelled}


def verdict_changes(base: dict[str, str], new: dict[str, str], expected: dict[str, str | None]) -> dict:
    """Messages whose verdict differs from the baseline, and demo verdicts lost (right at the
    baseline, wrong now). ``new_correct`` is None where the message has no expected label."""
    changed = []
    for message_id, old in base.items():
        if new[message_id] != old:
            want = expected.get(message_id)
            changed.append({"id": message_id, "old": old, "new": new[message_id], "expected": want,
                            "new_correct": None if want is None else new[message_id] == want})
    lost_demo = [m for m, want in expected.items() if want is not None and base[m] == want and new[m] != want]
    return {"verdict_changes": changed, "lost_demo_verdicts": lost_demo}


def propose(settings: list[dict], rule: dict, cost: str) -> dict:
    """The cheapest setting (lowest ``cost`` field) that meets every rule limit.

    rule: max_lost_demo, max_lost_relevant, max_verdict_changes. Ties go to the longer
    max_length, because the relevance floor was tuned at 512. The baseline always meets
    the rule (it is compared with itself), so there is always an answer."""
    def passes(item: dict) -> list[str]:
        failed = []
        if len(item["lost_demo_verdicts"]) > rule["max_lost_demo"]:
            failed.append("lost_demo")
        if len(item["lost_relevant"]) > rule["max_lost_relevant"]:
            failed.append("lost_relevant")
        if len(item["verdict_changes"]) > rule["max_verdict_changes"]:
            failed.append("verdict_changes")
        return failed

    verdicts = {item["name"]: passes(item) for item in settings}
    eligible = [item for item in settings if not verdicts[item["name"]]]
    best = min(eligible, key=lambda item: (item[cost], -item["max_length"], -item["depth"]))
    return {"setting": {"rerank_depth": best["depth"], "reranker_max_length": best["max_length"]},
            "name": best["name"], "cost_field": cost, "failed_rules": verdicts}
