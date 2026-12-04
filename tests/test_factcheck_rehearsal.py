import json

import pytest

from verifact.experiments.factcheck_matrix import prepare_rehearsal, success_section
from verifact.experiments.factcheck_rehearsal import (ARM_FILES, NEI_SOURCE, audit_nei, build_mix, build_nei_pairs,
                                                      mix_part, overlap_distribution, overlap_only_baseline_3way,
                                                      passage_hash, write_report_hashes)
from verifact.experiments.checkpoints import job_identity
from verifact.io import write_jsonl
from verifact.labels import NEI, REFUTES, SUPPORTS

SETTINGS = {"bm25_ranks": [5, 20], "bm25_slack": 40, "random_max_overlap": 0.2, "neutral_min": 0.9,
            "oversample": 2.5, "min_pool": 5}
TOPICS = ["minister", "flood", "temple", "cricket", "vaccine", "election", "bridge", "festival", "railway", "school"]


class FakeScorer:
    """Neutral, unless the passage says "confirms": then it entails."""

    def __init__(self):
        self.calls = 0

    def score(self, pairs, phase):
        self.calls += len(pairs)
        result = []
        for evidence, claim in pairs:
            entails = "confirms" in evidence.split()
            result.append({"neutral": 0.05 if entails else 0.95, "entailment": 0.9 if entails else 0.02,
                           "contradiction": 0.05 if entails else 0.03})
        return result


def factcheck_rows(prefix, n, lang="en"):
    rows = []
    for index in range(n):
        topic = TOPICS[index % len(TOPICS)]
        rows.append({"id": f"{prefix}-{index}", "claim": f"{topic} viral post claims story x{prefix}{index}",
                     "evidence": f"{topic} report checked village records story y{prefix}{index}"
                                 + (" confirms" if index % 4 == 0 else ""),
                     "label": (SUPPORTS, REFUTES)[index % 2], "lang": lang, "source": "google-factcheck",
                     "publisher_domain": "example.org", "canonical_article_url": f"https://example.org/{prefix}/{index // 2}"})
    return rows


def test_nei_pairs_are_half_random_half_bm25_neutral_and_from_other_articles():
    rows = factcheck_rows("train", 60)
    blocked = {passage_hash(rows[7]["evidence"])}
    scorer = FakeScorer()
    pairs, stats = build_nei_pairs(rows, "train", 10, blocked, scorer, SETTINGS, set(), seed=1)
    assert stats["by_method"] == {"random": 5, "bm25": 5} and len(pairs) == 10
    assert all(row["label"] == NEI and row["source"] == NEI_SOURCE for row in pairs)
    assert all(row["claim_article"] not in row["evidence_articles"] for row in pairs)
    assert all("confirms" not in row["evidence"] for row in pairs)  # the NLI screen held
    assert all(row["claim_overlap"] < 0.2 for row in pairs if row["nei_method"] == "random")
    assert all(5 <= row["bm25_rank"] <= 20 for row in pairs if row["nei_method"] == "bm25")
    assert len({row["claim_row_id"] for row in pairs}) == 10 and len({row["evidence_hash"] for row in pairs}) == 10
    assert rows[7]["evidence"] not in {row["evidence"] for row in pairs}
    with pytest.raises(ValueError, match="NEI pairs passed"):
        build_nei_pairs(rows[:12], "train", 40, set(), FakeScorer(), SETTINGS, set(), seed=1)


def test_nei_audit_rejects_a_passage_shared_with_another_split():
    splits = {"train": factcheck_rows("train", 30), "dev": factcheck_rows("dev", 30)}
    nei = {"train": build_nei_pairs(splits["train"], "train", 6, set(), FakeScorer(), SETTINGS, set(), 1)[0]}
    counts = audit_nei(nei, splits, {"xfact_test": []})
    assert counts["train"]["rows"] == 6 and counts["train"]["passage_in_other_split"] == 0
    leaked = {**splits, "dev": splits["dev"] + [{**splits["dev"][0], "id": "dev-x", "evidence": nei["train"][0]["evidence"]}]}
    with pytest.raises(ValueError, match="passage_in_other_split"):
        audit_nei(nei, leaked, {})
    with pytest.raises(ValueError, match="passage_in_external_eval"):
        audit_nei(nei, splits, {"fever_dev": [{"evidence": nei["train"][1]["evidence"]}]})


def fever_rows(n):
    labels = (SUPPORTS, REFUTES, NEI)
    return [{"id": f"fever-train-{index}", "claim": f"fever claim {index}", "evidence": "page text",
             "label": labels[index % 3], "lang": "en", "source": "fever"} for index in range(n)]


def test_mix_has_the_shares_and_the_control_matches_its_labels():
    factcheck = factcheck_rows("train", 30)
    fever = fever_rows(300)
    hindi = [{"id": f"fever-train-{index}-mt-hi", "claim": f"हिंदी दावा {index}", "orig_claim": f"fever claim {index}",
              "evidence": "page text", "label": (SUPPORTS, REFUTES, NEI)[index % 3], "lang": "hi", "source": "fever-mt"}
             for index in range(40)] + [{**fever[200], "id": "english-in-hindi-file"}]
    held_out = {"fever_dev": [{"claim": "fever claim 299"}]}
    settings = {"seed": 3, "shares": {"factcheck": 0.5, "fever": 0.35, "hindi": 0.15}, "fever_dev_rows": 9,
                "extra_fever_nei": 10}
    mix, stats = build_mix(factcheck, fever, hindi, held_out, settings)
    assert stats["total"] == 80
    assert stats["parts"] == {"factcheck": 30, "fever": 28, "fever_extra_nei": 10, "hindi": 12}
    assert stats["labels"]["factcheck"] == stats["labels"]["control"]
    assert stats["control_replacement"] == {SUPPORTS: 15, REFUTES: 15}  # no NEI in the fact-check share
    stage3b, control = mix["arms"]["factcheck"], mix["arms"]["control"]
    assert sum(mix_part(row) == "factcheck" for row in stage3b) == 30
    assert not any(row["source"] == NEI_SOURCE for row in stage3b + control)
    assert not any(mix_part(row) == "factcheck" for row in control)
    shared = lambda rows: sorted(row["id"] for row in rows if mix_part(row) != "factcheck")  # noqa: E731
    replaced = {row["id"] for row in control} - {row["id"] for row in stage3b}
    assert shared(stage3b) == sorted(set(shared(control)) - replaced), "arms differ outside the fact-check share"
    assert stats["labels"]["factcheck"][NEI] == 10 + 28 // 3 + sum(row["label"] == NEI for row in stage3b
                                                                    if mix_part(row) == "hindi")
    claims = {row["claim"] for row in stage3b + control}
    hindi_originals = {row["orig_claim"] for row in stage3b if mix_part(row) == "hindi"}
    assert not hindi_originals & claims, "a Hindi row's English original also appears as a FEVER row"
    assert "fever claim 299" not in claims and "english-in-hindi-file" not in {row["id"] for row in stage3b}
    assert not {row["claim"] for row in mix["fever_dev"]} & claims and len(mix["fever_dev"]) == 9


def test_overlap_distribution_and_three_way_overlap_baseline():
    rows = []
    for index in range(30):
        rows.append({"claim": f"alpha bravo charlie {index}", "evidence": f"alpha bravo charlie {index}", "label": SUPPORTS})
        rows.append({"claim": f"delta echo foxtrot {index}", "evidence": f"delta echo golf {index}", "label": REFUTES})
        rows.append({"claim": f"hotel india juliet {index}", "evidence": "kilo lima mike november", "label": NEI})
    distribution = overlap_distribution(rows, set())
    assert distribution[NEI]["mean"] == 0 and distribution[SUPPORTS]["mean"] == 1
    assert len(distribution[REFUTES]["deciles"]) == 9
    result = overlap_only_baseline_3way(rows, {"all": rows, "nei_only": [row for row in rows if row["label"] == NEI]},
                                        set())
    assert result["all"]["macro_f1"] > 0.9 and result["nei_only"]["recall"][NEI] == 1.0
    assert result["train_labels"] == {SUPPORTS: 30, REFUTES: 30, NEI: 30}


def _scores(macro, nei_recall, in_domain):
    metrics = {"fever_dev": {"macro_f1": macro, f"{NEI}/recall": nei_recall},
               "hindi_test": {"macro_f1": macro, f"{NEI}/recall": nei_recall, f"{NEI}/support": 142},
               "test_time": {"macro_f1": in_domain}, "test_publisher": {"macro_f1": in_domain}}
    return {name: {"original": values} for name, values in metrics.items()}


def test_success_criteria_pass_and_fail():
    criteria = {"max_regression": 0.02, "fever_nei_recall": 0.8, "hindi_nei_recall": 0.7, "in_domain_macro_f1": 0.9}
    names = {"baseline": "Start", "factcheck": "Stage 3b", "control": "Control"}
    good = {seed: {"baseline": _scores(0.90, 0.86, 0.60), "factcheck": _scores(0.89, 0.82, 0.94),
                   "control": _scores(0.89, 0.83, 0.70)} for seed in (1, 2)}
    text = "\n".join(success_section(good, criteria, names))
    assert "Stage 3b meets the success criteria" in text and "95% CI" in text and "FAIL" not in text
    bad = {seed: {**scores, "factcheck": _scores(0.85, 0.40, 0.94)} for seed, scores in good.items()}
    text = "\n".join(success_section(bad, criteria, names))
    assert "does NOT meet" in text and "FAIL (soft)" in text


def test_prepare_rehearsal_checks_hashes_and_builds_the_three_way_test(tmp_path):
    splits = {"train": factcheck_rows("train", 30), "dev": factcheck_rows("dev", 30),
              "test_time": factcheck_rows("test", 30), "test_publisher": factcheck_rows("pub", 10)}
    nei = {"test_time": build_nei_pairs(splits["test_time"], "test_time", 4, set(), FakeScorer(), SETTINGS,
                                        set(), 1)[0]}
    target = tmp_path / "stage3b"
    write_jsonl(nei["test_time"], target / "nei_test_time.jsonl")
    write_jsonl(splits["train"] + fever_rows(6), target / ARM_FILES["factcheck"])
    write_jsonl(fever_rows(40)[6:] + fever_rows(6), target / ARM_FILES["control"])
    write_jsonl(splits["dev"], target / "dev.jsonl")
    report = {"references_sha256": {"fixture": "x"}, "files": write_report_hashes(target),
              "collection_sha256": {name: job_identity(sorted(row["id"] for row in splits[name]))
                                    for name in ("train", "dev", "test_time")}}
    (target / "report.json").write_text(json.dumps(report), encoding="utf-8")
    data = {"train": splits["train"], "reference_hashes": {"fixture": "x"}, "files": {"dev": "old"},
            "held_out": {"factcheck_dev": splits["dev"], "test_time": splits["test_time"],
                         "test_publisher": splits["test_publisher"], "fever_dev": [], "hindi_test": [],
                         "xfact_test": [], "xfact_ood": []}}
    prepared = prepare_rehearsal(data, target, tmp_path / "inputs")
    assert prepared["files"]["dev"] == target / "dev.jsonl"
    assert len(prepared["held_out"]["test_time_3way"]) == 34
    assert set(prepared["arm_files"]) == {"factcheck", "control"}
    write_jsonl(fever_rows(5), target / ARM_FILES["control"])
    with pytest.raises(ValueError, match="changed since it was built"):
        prepare_rehearsal(data, target, tmp_path / "inputs")


def test_several_candidates_per_claim_still_give_one_pair_per_claim():
    rows = factcheck_rows("train", 60)
    settings = {**SETTINGS, "candidates_per_claim": 3, "oversample": 1.0}
    pairs, stats = build_nei_pairs(rows, "train", 10, set(), FakeScorer(), settings, set(), seed=4)
    assert len({row["claim_row_id"] for row in pairs}) == len(pairs) == 10
    assert stats["screen"]["random"]["candidates"] > 5  # more than one candidate per claim was scored
