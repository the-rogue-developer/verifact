import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from verifact.config import load_config
from verifact.experiments.factcheck_data import (_contrastive_pairs, _negation_by_label, _negation_gap,
                                                finalize_train, finalize_train_matched)
from verifact.experiments.factcheck_nli import (IndependentScorer, _corrections, candidate_rows, claim_only_baseline,
                                                clean_correction, merge_scores,
                                                copy_similarity_sweep, drop_near_copy_pairs, limit_negation, near_copy,
                                                incomplete_claim, match_overlap, overlap_bin_edges,
                                                overlap_histogram, overlap_only_baseline, screen_reviews,
                                                unsupported_share)
from verifact.labels import REFUTES, SUPPORTS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "factcheck_data.yaml"


def _prob(contradiction=0.02, entailment=0.02):
    return {"contradiction": contradiction, "entailment": entailment,
            "neutral": 1 - contradiction - entailment}


def test_nli_requires_joint_window_and_prefers_affirmative_correction():
    config = load_config(CONFIG)
    correct = "Traffic archives place the recording in a Gujarat town during an annual street parade in 2021."
    partial = "The newspaper wrote an article about the Delhi street parade and discussed crowd sizes."
    rows = [{
        "id": "a", "url": "https://example.test/a", "label": REFUTES,
        "claim": "The video shows a Delhi street parade recorded in 2025.",
        "article_title": "The video is from Gujarat, not Delhi",
        "evidence_windows": [{"text": partial, "category": "body_reasoning"},
                             {"text": correct, "category": "conclusion"}],
    }, {
        "id": "b", "url": "https://example.test/b", "label": REFUTES,
        "claim": "The recording shows violence during a police operation.",
        "article_title": "The police operation was filmed in a studio",
        "evidence_windows": [{"text": "Production credits show the police operation was filmed in a studio for a drama.",
                              "category": "findings"}],
    }, {
        "id": "c", "url": "https://example.test/c", "label": REFUTES,
        "claim": "The bridge collapsed after the storm.",
        "article_title": "The bridge was never damaged",
        "evidence_windows": [{"text": "The bridge collapsed after the storm. Officials are investigating.",
                              "category": "conclusion"}],
    }]

    class Scorer:
        def score(self, pairs, phase):
            if phase == "original claims":
                assert all(premise != rows[2]["evidence_windows"][0]["text"] for premise, _ in pairs)
                return [_prob(contradiction=0.92) if premise != partial else _prob() for premise, _ in pairs]
            assert all(premise != partial for premise, _ in pairs)
            return [_prob(entailment=0.97 if "not Delhi" in claim else 0.93) if premise == correct else _prob()
                    for premise, claim in pairs]

    kept, audit, drops = screen_reviews(rows, config, Scorer(), lambda _: False)
    assert drops == {"near_copy_original": 1}
    assert [entry["outcome"] for entry in audit] == [
        "qualified_contrastive", "refutes_only_no_entailed_correction", "near_copy_original",
    ]
    assert kept[0]["evidence"] == correct
    assert kept[0]["nli_candidates"][0]["claim"] == "The video is from Gujarat"
    assert kept[0]["unconstrained_negation"]
    assert kept[0]["nli_candidates"][0]["corrected"]["entailment"] == 0.93

    class NoReferences:
        def matches(self, row):
            return []

    splits = {"train": kept}
    counts = _contrastive_pairs(splits, NoReferences(), config["title_support"])
    assert counts["headline"] == 1
    original, _, corrected = splits["train"]
    assert original["evidence"] == corrected["evidence"]
    assert original["contrast_group_id"] == corrected["contrast_group_id"]
    assert corrected["nli_scores"]["original"]["contradiction"] == 0.92
    assert corrected["nli_scores"]["corrected"]["entailment"] == 0.93


def test_near_copy_checks_sentences_inside_a_longer_passage():
    assert near_copy("The official confirmed the road was open. The statement was published yesterday.",
                     "The official confirmed the road was open!", 0.84)
    assert not near_copy("The train departed Surat for Mumbai in April.", "The footage comes from Delhi.", 0.84)


def test_negation_cap_keeps_original_refutations_and_unpairs_removed_supports():
    positives = [{"id": f"s-{i}", "claim": "This did not happen" if i < 6 else "A genuine article",
                  "label": SUPPORTS, "contrast_group_id": f"p-{i}"} for i in range(16)]
    negatives = [{"id": f"r-{i}", "claim": "A viral claim",
                  "label": REFUTES, "contrast_group_id": f"p-{i}"} for i in range(16)]
    retained, removed = limit_negation(positives + negatives, ["not"], 0.10, 42)
    assert removed == 5
    assert sum(row["label"] == REFUTES for row in retained) == 16
    assert sum(row["label"] == SUPPORTS and "not" in row["claim"] for row in retained) == 1
    assert sum(row["label"] == REFUTES and "contrast_group_id" not in row for row in retained) == 5


def test_claim_only_baseline_reuses_training_vectorizer_and_reports_majority():
    config = load_config(CONFIG)
    train = [{"claim": text, "label": label, "evidence": "ignore this"}
             for text, label in [("a crane lifted heavy rocks", SUPPORTS), ("large crane engine", SUPPORTS),
                                 ("city flood rainfall storm", REFUTES), ("heavy rain flood storm", REFUTES)]]
    split = [train[0], {**train[2], "claim": "a flood after the rain"}, train[3]]
    result = claim_only_baseline({"train": train, "test_time": split, "test_publisher": [train[0]]},
                                 config["claim_only_baseline"])
    assert result["test_time"]["majority_rate"] == 2 / 3
    assert result["test_publisher"]["majority_rate"] == 1
    assert result["test_time"]["n"] == 3



def test_nli_does_not_score_a_reposted_rumour_as_article_evidence():
    config = load_config(CONFIG)
    row = {"id": "repost", "url": "https://example.test/repost", "label": REFUTES,
           "claim": "The footage showed an earthquake in Lucknow",
           "evidence_windows": [{
               "text": "Facebook user Anonymous shared the video with the caption, this happened in Kanpur.",
               "category": "body_reasoning",
           }]}

    class NoPairs:
        def score(self, pairs, phase):
            assert pairs == []
            return []

    kept, audit, drops = screen_reviews([row], config, NoPairs(), lambda _: False)
    assert not kept
    assert drops == {"no_safe_article_window": 1}
    assert audit[0]["attributed_repost_windows"] == 1


def test_correction_cleaning_rejects_verdicts_process_reports_and_fragments():
    settings = load_config(CONFIG)["independent_nli"]["corrections"]
    # A trailing verdict clause is removed; the factual part survives.
    assert clean_correction("यह वीडियो बिहार का नहीं है, वायरल दावा गलत", settings) == ("यह वीडियो बिहार का नहीं है", None)
    assert clean_correction("CM Yogi did not announce new elections, deepfake video viral", settings)[0] == (
        "CM Yogi did not announce new elections")
    assert clean_correction("The viral claim about the minister is false.", settings) == (None, "verdict_statement")
    assert clean_correction("We found the video on a YouTube channel from 2018", settings)[1] == "fact_checker_process"
    assert clean_correction("A keyword search did not yield any credible reports", settings)[1] == "fact_checker_process"
    assert clean_correction("Vishvas News confirmed the photo is from Kolkata", settings)[1] == "fact_checker_process"
    assert clean_correction("उस दौरान प्रदर्शनकारियों की पुलिस से झड़प हुई थी", settings)[1] == "context_dependent"
    assert clean_correction("He was speaking at a rally in Patna", settings)[1] == "context_dependent"
    assert clean_correction("a video of police beating two men in Madhya Pradesh is", settings)[1] == "fragment"
    assert clean_correction("The photograph is from a rally in Kolkata in 2019", settings)[1] is None


def test_distribution_headlines_are_not_used_as_corrections():
    config = load_config(CONFIG)
    suffix = config["title_support"]["distribution_suffix"]
    assert re.sub(suffix, "", "Old video of a fire is falsely shared as Delhi riots", flags=re.I) == "Old video of a fire"
    rejected = Counter()
    row = {"claim": "The video shows Delhi riots in 2025",
           "article_title": "Old video of a fire is falsely shared as Delhi riots",
           "conclusion_candidates": ["The fire took place at a Surat textile market in 2019."]}
    proposals = _corrections(row, config, lambda _: False, rejected)
    assert proposals == [("The fire took place at a Surat textile market in 2019.", "conclusion")]
    assert rejected == {"distribution_headline": 1}


def test_entailed_correction_must_mention_what_it_claims():
    config = load_config(CONFIG)
    window = "The video of people raising slogans is from an immersion ceremony in Thane in 2018."
    row = {"id": "u", "url": "https://example.test/u", "label": REFUTES,
           "claim": "The video of people raising slogans was filmed at JNU in Delhi.",
           "article_title": "The video of people raising slogans was uploaded by the Limra Times channel in October 2018",
           "conclusion_candidates": ["The slogans were raised at an immersion ceremony in Thane in 2018."],
           "evidence_windows": [{"text": window, "category": "conclusion"}]}
    stopwords = set(config["articles"]["reasoning"]["topic_stopwords"])
    assert unsupported_share(window, row["article_title"], stopwords) > config["independent_nli"]["max_unsupported_share"]

    class Scorer:
        def score(self, pairs, phase):
            assert all("Limra" not in hypothesis for _, hypothesis in pairs)
            return [_prob(contradiction=0.95) if phase == "original claims" else _prob(entailment=0.96)
                    for _ in pairs]

    kept, audit, _ = screen_reviews([row], config, Scorer(), lambda _: False)
    assert audit[0]["unsupported_corrections"] == 1
    assert audit[0]["selected_correction"].startswith("The slogans were raised")
    assert kept[0]["evidence"] == window


def test_final_guard_drops_pairs_whose_evidence_copies_the_claim():
    evidence = "The daughter of a TMC leader was attacked in Jalpaiguri. A video of it is falsely linked to an actor."
    rows = [{"id": "r", "claim": "The video shows an actor being attacked.", "evidence": evidence,
             "label": REFUTES, "contrast_group_id": "r"},
            {"id": "r-correction", "claim": "The daughter of a TMC leader was attacked in Jalpaiguri.",
             "evidence": evidence, "label": SUPPORTS, "contrast_group_id": "r"}]
    kept, removed = drop_near_copy_pairs(rows, 0.84)
    assert removed == 1
    assert [row["id"] for row in kept] == ["r"]
    assert "contrast_group_id" not in kept[0]


def test_negation_cap_runs_before_label_balancing():
    config = load_config(CONFIG)
    supports = [{"id": f"s{i}", "claim": "It is not from Delhi" if i < 8 else "It is from Surat",
                 "label": SUPPORTS, "contrast_group_id": f"g{i}", "correction_source": "headline",
                 "publisher_domain": "example.in", "lang": "en"} for i in range(12)]
    refutes = [{"id": f"g{i}", "claim": "It shows Delhi", "label": REFUTES, "contrast_group_id": f"g{i}",
                "publisher_domain": "example.in", "lang": "en"} for i in range(30)]
    rows, _, removed = finalize_train(supports + refutes, config, 0.10)
    labels = Counter(row["label"] for row in rows)
    # No REFUTES claim is negated, so a 10-point gap allows at most 10% negated SUPPORTS:
    # with 4 affirmative SUPPORTS that is int(0.1 * 4 / 0.9) = 0 negated ones.
    assert removed == 8
    assert labels[SUPPORTS] == 4
    # Balancing then caps REFUTES at 60% of the train set: 4 * 0.6 / 0.4 = 6.
    assert labels[REFUTES] == 6


def test_scorer_never_caches_skipped_overlength_pairs(tmp_path):
    import torch

    config = {**load_config(CONFIG)["independent_nli"], "max_length": 4, "batch_size": 8}
    scorer = IndependentScorer(config, tmp_path / "scores.sqlite")

    class Tokenizer:
        def __call__(self, premises, hypotheses, **_):
            return {"input_ids": [[1] * len(f"{p} {h}".split()) for p, h in zip(premises, hypotheses)]}

        def pad(self, rows, return_tensors):
            class Batch(dict):
                def to(self, _):
                    return self
            return Batch(input_ids=torch.ones(len(rows), 4, dtype=torch.long))

    class Model:
        calls = 0

        def __call__(self, input_ids):
            Model.calls += 1
            return SimpleNamespace(logits=torch.tensor([[0.0, 0.0, 5.0]] * len(input_ids)))

    scorer.model, scorer.tokenizer, scorer.torch = Model(), Tokenizer(), torch
    scorer.labels = ["entailment", "neutral", "contradiction"]
    short, long = ("a b", "c"), ("a b c d e", "f g")
    first = scorer.score([short, long], "test")
    assert first[1]["skipped_too_long"] and first[0]["contradiction"] > 0.9
    scorer.config = {**config, "max_length": 16}
    second = scorer.score([short, long], "test")
    assert Model.calls == 2  # only the formerly skipped pair is scored again
    assert not second[1].get("skipped_too_long")


def test_correction_needs_a_verb_and_a_sentence_start():
    settings = load_config(CONFIG)["independent_nli"]["corrections"]
    assert clean_correction("Image of the minister in police custody", settings)[1] == "no_main_verb"
    assert clean_correction("पुलिस की बर्बरता का दृश्य", settings)[1] == "no_main_verb"
    assert clean_correction("and then the crowd moved towards the station", settings)[1] == "lowercase_start"
    assert clean_correction("During that time the protesters clashed with police", settings)[1] == "context_dependent"
    assert clean_correction("हमने पाया कि वीडियो पुराना है", settings)[1] == "fact_checker_process"
    assert clean_correction("यह दावा फर्जी है", settings)[1] == "verdict_statement"
    # Hindi is verb-final: a sentence ending in है is complete, not a fragment.
    assert clean_correction("यह वीडियो मध्य प्रदेश का है", settings) == ("यह वीडियो मध्य प्रदेश का है", None)
    assert clean_correction("The minister inaugurated the bridge in 2019", settings)[1] is None


def test_copy_similarity_sweep_counts_supports_only():
    rows = [{"label": SUPPORTS, "claim": "The bridge opened in 2019", "evidence": "The bridge opened in 2019."},
            {"label": SUPPORTS, "claim": "The rally was held in Kolkata",
             "evidence": "Records place the gathering at a stadium in Kolkata during February."},
            {"label": REFUTES, "claim": "The bridge opened in 2019", "evidence": "The bridge opened in 2019."}]
    sweep = copy_similarity_sweep(rows, [0.84, 0.3])
    assert sweep == {"supports": 2, "removed_at": {"0.84": 1, "0.3": 2}}


def test_openers_are_stripped_and_early_pronouns_rejected():
    settings = load_config(CONFIG)["independent_nli"]["corrections"]
    assert clean_correction("This suggests that the video is from Delhi", settings) == ("The video is from Delhi", None)
    assert clean_correction("In reality, Sushila Karki became the interim Prime Minister", settings)[0] == (
        "Sushila Karki became the interim Prime Minister")
    assert clean_correction("इससे साफ होता है कि यह वीडियो उदयपुर का है", settings)[0] == "यह वीडियो उदयपुर का है"
    assert clean_correction("In the video, he can be heard praising the army", settings)[1] == "context_dependent"


def test_cut_off_original_claims_are_dropped_before_scoring():
    config = load_config(CONFIG)
    assert incomplete_claim("Rajnath Singh said,", config["independent_nli"]["corrections"])
    assert not incomplete_claim("Rajnath Singh said the army is upset.", config["independent_nli"]["corrections"])
    row = {"id": "cut", "url": "https://example.test/cut", "label": REFUTES, "claim": "After the resignation, Salman said,",
           "evidence_windows": [{"text": "Salman congratulated an actor in October 2022 about a film.",
                                 "category": "conclusion"}]}

    class NoPairs:
        def score(self, pairs, phase):
            assert pairs == []
            return []

    kept, audit, drops = screen_reviews([row], config, NoPairs(), lambda _: False)
    assert not kept and drops == {"incomplete_original_claim": 1}


def test_missing_context_referents_are_rejected_but_the_viral_item_is_not():
    settings = load_config(CONFIG)["independent_nli"]["corrections"]
    for text in ["राहुल गांधी इसी यात्रा में शामिल होने के लिए बेगूसराय पहुंचे थे।",
                 "This yatra was organised by the Congress in 2025",
                 "The video clearly shows that the turban was red",
                 "The turban was red at the press conference",
                 "अभी आरबीआई ने ऐसा कोई नोट जारी नहीं किया है।"]:
        assert clean_correction(text, settings)[1] == "missing_context", text
    for text in ["यह वीडियो मध्य प्रदेश का है", "This viral video is from Gujarat",
                 "The turban worn by Akhilesh Yadav was red", "इस वायरल वीडियो का बिहार से कोई संबंध नहीं है"]:
        assert clean_correction(text, settings)[1] is None, text


def test_downloaded_scores_merge_and_candidates_load_from_either_cache(tmp_path):
    import json
    import sqlite3

    for name, rows in (("local", [("a", "1")]), ("kaggle", [("a", "9"), ("b", "2")])):
        with sqlite3.connect(tmp_path / f"{name}.sqlite") as db:
            db.execute("CREATE TABLE scores (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.executemany("INSERT INTO scores VALUES (?,?)", rows)
    assert merge_scores(tmp_path / "kaggle.sqlite", tmp_path / "local.sqlite") == 1
    with sqlite3.connect(tmp_path / "local.sqlite") as db:
        assert dict(db.execute("SELECT id, value FROM scores")) == {"a": "1", "b": "2"}

    pair = {"id": "r1", "claim": "c", "evidence_windows": []}
    (tmp_path / "candidates.jsonl").write_text(json.dumps({"outcome": [0, {}, pair, None, False]}) + "\n" +
                                               json.dumps({"outcome": [1, {}, None, "robots_denied", False]}) + "\n",
                                               encoding="utf-8")
    (tmp_path / "progress.jsonl").write_text(json.dumps({"outcome": [pair, None, False]}) + "\n{\"torn",
                                             encoding="utf-8")
    assert candidate_rows(tmp_path / "candidates.jsonl") == candidate_rows(tmp_path / "progress.jsonl") == [pair]


_SHARED = ["apple", "brick", "cedar", "delta"]
_FRESH = ["eagle", "flint", "grove", "heron"]


def _overlap_row(row_id, label, shared, *, negated=False, group=None, publisher="example.in"):
    """Evidence holds the four _SHARED words; the claim reuses `shared` of them (overlap shared / 4)."""
    claim = " ".join(_SHARED[:shared] + _FRESH[shared:]) + (" not" if negated else "")
    row = {"id": row_id, "label": label, "claim": claim, "evidence": " ".join(_SHARED) + " zebra",
           "publisher_domain": publisher, "lang": "en"}
    if group:
        row["contrast_group_id"] = group
    return row


def _skewed_rows():
    # SUPPORTS overlap a lot (3-4 of 4 words); REFUTES are spread over 0-4.
    rows = [_overlap_row(f"s{i}", SUPPORTS, 4 if i % 2 else 3) for i in range(40)]
    rows += [_overlap_row(f"r{i}", REFUTES, i % 5) for i in range(150)]
    return rows


def test_overlap_matching_gives_both_labels_the_same_overlap_distribution():
    rows = _skewed_rows()
    edges = overlap_bin_edges(rows, set(), 10)
    before = overlap_histogram(rows, set(), edges)
    assert before[SUPPORTS]["mean"] - before[REFUTES]["mean"] > 0.3
    kept, info = match_overlap(rows, set(), edges, 0.6, 7)
    after = overlap_histogram(kept, set(), edges)
    assert after[SUPPORTS]["bin_shares"] == after[REFUTES]["bin_shares"]
    assert after[SUPPORTS]["mean"] == after[REFUTES]["mean"]
    # REFUTES below the lowest SUPPORTS overlap have no partner and are removed.
    assert min(1 - unsupported_share(row["evidence"], row["claim"], set()) for row in kept) == 0.75
    # Each cell holds 60/40: 30 REFUTES per 3- or 4-word bin allow 20 SUPPORTS each.
    assert Counter(row["label"] for row in kept) == {SUPPORTS: 40, REFUTES: 60}
    assert info["removed"] == {SUPPORTS: 0, REFUTES: 90}


def test_overlap_matching_keeps_the_partner_of_a_kept_correction_and_single_label_groups():
    rows = [_overlap_row("s", SUPPORTS, 4, group="g"), _overlap_row("g", REFUTES, 4, group="g")]
    rows += [_overlap_row(f"r{i}", REFUTES, 4) for i in range(5)]
    rows += [_overlap_row("other", REFUTES, 0, publisher="only-refutes.in")]
    kept, info = match_overlap(rows, set(), [], 0.6, 1)
    ids = {row["id"] for row in kept}
    assert {"s", "g", "other"} <= ids and len(ids) == 4  # 1 SUPPORTS, round(1.5) = 2 REFUTES, the solo group
    assert next(row for row in kept if row["id"] == "g")["contrast_group_id"] == "g"
    assert info["single_label_groups"][0]["publisher"] == "only-refutes.in"


def test_matched_train_keeps_the_negation_gap_and_stays_matched():
    config = load_config(CONFIG)
    rows = _skewed_rows()
    for row in rows[:20]:  # half the SUPPORTS claims are negated; no REFUTES are
        row["claim"] += " not"
    kept, _, negated, info = finalize_train_matched(rows, config, 0.10, set())
    markers = config["title_support"]["negation"]
    assert _negation_gap(_negation_by_label(kept, markers)) <= 0.10
    assert negated > 0 and info["converged"]
    assert info["after"][SUPPORTS]["bin_shares"] == info["after"][REFUTES]["bin_shares"]


def test_overlap_only_baseline_finds_an_overlap_shortcut():
    train = [_overlap_row(f"s{i}", SUPPORTS, 4) for i in range(40)]
    train += [_overlap_row(f"r{i}", REFUTES, i % 2) for i in range(60)]
    test = [_overlap_row(f"t{i}", SUPPORTS if i < 30 else REFUTES, 4 if i < 30 else i % 2) for i in range(60)]
    report = overlap_only_baseline(train, {"test_time": test, "test_publisher": []}, set())
    assert report["test_time"]["majority_rate"] == 0.5
    assert report["test_time"]["accuracy_minus_majority"] > 0.3
    assert report["test_publisher"] == {"n": 0}
