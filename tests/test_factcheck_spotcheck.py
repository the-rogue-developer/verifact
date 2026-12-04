import pytest

from verifact.experiments.factcheck_spotcheck import (anchors, export_spotcheck, grounded_rate, missing_anchors,
                                                      read_sheet, rule_effects, stricter_rules, wilson_interval,
                                                      write_sheet)
from verifact.labels import REFUTES, SUPPORTS


def _derived(index, lang, claim="Sunny Deol contested from Gurdaspur in 2019.", evidence="", entailment=0.97):
    return {"id": f"{lang}-{index}-correction", "lang": lang, "label": SUPPORTS, "correction_source": "conclusion",
            "claim": claim, "evidence": evidence or "Sunny Deol visited the Gurdwara.",
            "nli_scores": {"corrected": {"entailment": entailment}}}


def test_export_stratifies_by_language_and_only_takes_derived_supports(tmp_path):
    rows = [_derived(i, "en") for i in range(50)] + [_derived(i, "hi") for i in range(5)]
    rows += [{**_derived(99, "en"), "correction_source": None}, {**_derived(98, "en"), "label": REFUTES}]
    sample = export_spotcheck(rows, {"en": 40, "hi": 20}, 1)
    assert sum(row["id"].startswith("en-") for row in sample) == 40
    assert sum(row["id"].startswith("hi-") for row in sample) == 5  # only five Hindi rows exist
    assert all(row["grounded"] == "" and row["nli_entailment"] == 0.97 for row in sample)
    assert not {"en-99-correction", "en-98-correction"} & {row["id"] for row in sample}
    path = tmp_path / "sheet.csv"
    write_sheet(sample, path)
    assert read_sheet(path)[0].keys() == {"id", "claim", "evidence", "nli_entailment", "grounded", "note"}


def test_wilson_interval_and_grounded_rate():
    low, high = wilson_interval(48, 60)
    assert 0.68 < low < 0.69 and 0.88 < high < 0.89
    assert wilson_interval(10, 10)[1] == 1.0
    sheet = [{"grounded": "yes"}] * 3 + [{"grounded": " No "}, {"grounded": ""}]
    result = grounded_rate(sheet)
    assert (result["labelled"], result["grounded"], result["rate"], result["unlabelled"]) == (4, 3, 0.75, 1)
    with pytest.raises(ValueError, match="yes, no or empty"):
        grounded_rate([{"grounded": "maybe"}])


def test_anchor_rule_needs_names_and_numbers_including_devanagari_digits():
    assert anchors("Sunny Deol contested as a BJP candidate from Gurdaspur in 2019", set()) == (
        {"2019"}, {"deol", "bjp", "gurdaspur"})
    row = _derived(1, "en", "Sunny Deol contested as a BJP candidate from Gurdaspur.",
                   "Sunny Deol launched his campaign for the 2019 elections.")
    assert missing_anchors(row, set()) == ["bjp", "gurdaspur"]
    hindi = _derived(2, "hi", "मामला सितंबर 2021 का है।", "सितंबर २०२१ में मूर्ति निकली थी।")
    assert missing_anchors(hindi, set()) == []
    assert missing_anchors({**hindi, "evidence": "सितंबर में मूर्ति निकली थी।"}, set()) == ["2021"]


def test_rule_effects_count_removals_and_judge_the_labelled_sample():
    good = _derived(1, "en", "Sunny Deol visited the Gurdwara.", "Sunny Deol visited the Gurdwara in Gurdaspur.",
                    entailment=0.99)
    bad = _derived(2, "en", "Sunny Deol contested from Gurdaspur.", entailment=0.93)
    sheet = [{"id": good["id"], "grounded": "yes"}, {"id": bad["id"], "grounded": "no"}]
    effects = rule_effects(stricter_rules(set(), 0.95), {"train": [good, bad], "dev": [bad]}, sheet)
    for effect in effects.values():
        assert effect["removed_derived_supports"] == {"train": 1, "dev": 1}
        assert (effect["ungrounded_removed"], effect["grounded_removed"]) == (1, 0)
        assert effect["grounded_rate_of_kept"] == 1.0
