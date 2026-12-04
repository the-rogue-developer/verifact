import pytest

from verifact.config import load_config
from verifact.data.debias_patterns import CueFinder, restates_then_debunks
from verifact.eval.challenge_sets import (balance, leak_audit, numeric_pairs, pattern_filters, same_topic_pairs,
                                          score_sets, select_pattern_pairs, set_baselines)
from verifact.experiments.factcheck_nli import unsupported_share
from verifact.experiments.factcheck_rehearsal import passage_hash
from verifact.labels import NEI, REFUTES, SUPPORTS

CONFIG = load_config("configs/challenge_sets.yaml")["challenge"]


def test_denial_finder_matches_english_and_hindi_without_word_regex():
    finder = CueFinder(CONFIG["denial"]["patterns"])
    assert finder("The RBI has not announced any plan to withdraw the notes.")
    assert finder("No such announcement was made by the ministry.")
    assert finder("बैंक ने ऐसी कोई घोषणा नहीं की है।")
    assert finder("यह दावा निराधार है।")
    assert finder("Officials denied the claims on Monday.")
    assert not finder("The RBI announced a new 100 rupee note in 2018.")
    assert not finder("प्रधानमंत्री ने रैली में भाषण दिया।")


def test_repeat_then_debunk_needs_a_restatement_and_a_rejection():
    filters = pattern_filters(CONFIG, set())
    claim = "Muslims attacked the temple in Kolkata"
    assert filters["repeat_debunk"](claim, "Posts said Muslims attacked the temple in Kolkata. This is false; "
                                           "the video is from Dhaka.")
    assert filters["repeat_debunk"](claim, "Muslims attacked the temple in Kolkata, but the video is not from India.")
    assert not filters["repeat_debunk"](claim, "The video was filmed in Dhaka in 2019 during a festival.")
    # A denial window that also restates and rejects the claim belongs to set 4 only.
    window = "Muslims attacked the temple in Kolkata, posts said. Police denied the claims."
    assert filters["repeat_debunk"](claim, window) and not filters["denial"](claim, window)
    coverage = lambda sentence, text: 1 - unsupported_share(sentence, text, set())  # noqa: E731
    debunk, contrast = CueFinder(CONFIG["repeat_debunk"]["debunk"]), CueFinder(CONFIG["repeat_debunk"]["contrast"])
    hindi = restates_then_debunks("मंदिर पर हमले का वीडियो कोलकाता का है। यह दावा गलत है।", "मंदिर पर हमले का वीडियो कोलकाता का है",
                                  coverage, debunk, contrast, 0.6)
    assert hindi and hindi["debunk"] == "later_sentence"


NUMBER_SETTINGS = {**CONFIG["numbers"], "pairs": {"en": 6, "hi": 2}, "rewrite_share": 0.5}


def number_sources():
    rows = [{"id": f"fever-{index}", "claim": f"The bridge opened in {1990 + index} with {index + 2} lanes.",
             "evidence": f"The bridge opened in {1990 + index} and has {index + 2} lanes.", "label": SUPPORTS,
             "lang": "en", "origin": "fever_dev"} for index in range(10)]
    rows += [{"id": f"hi-{index}", "claim": f"पुल वर्ष {2000 + index} में खुला था।", "evidence": f"The bridge opened in {2000 + index}.",
              "label": SUPPORTS, "lang": "hi-claim/en-evidence", "origin": "hindi_test"} for index in range(4)]
    return rows


def test_numeric_pairs_share_evidence_and_include_rewritten_supports():
    rows, stats = numeric_pairs(number_sources(), NUMBER_SETTINGS, seed=1)
    assert stats["pairs_en"] == 6 and stats["pairs_hi"] == 2
    by_pair = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], []).append(row)
    assert all(len(pair) == 2 and {row["label"] for row in pair} == {SUPPORTS, REFUTES}
               and pair[0]["evidence"] == pair[1]["evidence"] for pair in by_pair.values())
    assert stats["rewritten_en"] == 3 and stats["rewritten_hi"] == 1
    short, short_stats = numeric_pairs(number_sources(), {**NUMBER_SETTINGS, "pairs": {"en": 6, "hi": 40}}, seed=1)
    assert short_stats["pairs_hi"] == 4 and short_stats["rewritten_hi"] == 2  # half of the 4 built, not of 40
    rewritten = [row for row in rows if row["variant"].startswith("rewritten")]
    assert all(row["label"] == SUPPORTS and row["claim"] != row["evidence"] for row in rewritten)
    hindi = [row for row in rewritten if row["lang_group"] == "hi"]
    assert hindi and any("०" <= char <= "९" for char in hindi[0]["claim"])  # Devanagari digits, same value


class FakeScorer:
    def score(self, pairs, phase):
        return [{"neutral": 0.05 if "confirms" in evidence else 0.95, "entailment": 0.9 if "confirms" in evidence
                 else 0.02, "contradiction": 0.03} for evidence, _ in pairs]


def same_topic_inputs():
    claims, donors = [], []
    for index in range(8):
        topic = f"kumbh{index} prayagraj{index}"
        claims.append({"id": f"c{index}", "claim": f"Video shows {topic} stampede crowd", "label": (SUPPORTS, REFUTES)[index % 2],
                       "evidence": f"Video shows {topic} stampede crowd near ghat", "lang": "en",
                       "url": f"https://a.example/{index}", "origin": "test_time", "publisher_domain": "a.example"})
        for donor in range(3):
            text = (f"Video {topic} stampede crowd police deployed" + (" confirms" if donor == 0 else ""))
            donors.append({"id": f"d{index}-{donor}", "text": text, "category": "findings",
                           "article": f"https://b.example/{index}-{donor}", "article_claim": f"Unrelated rumour {donor}",
                           "hash": passage_hash(text), "lang_group": "en"})
    return claims, donors


def test_same_topic_pairs_keep_the_claim_and_take_a_neutral_window_from_another_article():
    claims, donors = same_topic_inputs()
    settings = {**CONFIG["same_topic"], "pairs": {"en": 4}, "overlap_tolerance": 1.0, "min_shared_topics": 1}
    rows, stats = same_topic_pairs(claims, donors, FakeScorer(), settings, set(), seed=2)
    assert stats["pairs_en_SUPPORTS"] == 2 and stats["pairs_en_REFUTES"] == 2
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair_id"], []).append(row)
    for pair in pairs.values():
        own, nei = sorted(pair, key=lambda row: row["label"] == NEI)
        assert own["claim"] == nei["claim"] and nei["label"] == NEI and own["label"] in {SUPPORTS, REFUTES}
        assert nei["donor_article"] != own["claim_article"] and "confirms" not in nei["evidence"]
    assert balance(rows, set())["labels"][NEI] == 4


def test_pattern_pairs_are_one_per_article_and_sets_stay_disjoint():
    def pair(index, lang="en"):
        claim = "दावा" if lang == "hi" else f"Claim {index}"
        return ({"id": f"r{index}", "claim": claim, "evidence": f"window {index}", "lang": lang,
                 "url": f"https://x.example/{index}", "nli_scores": {"original": {"contradiction": 0.9}}},
                {"claim": f"Correction {index}", "source": "headline", "corrected": {"entailment": 0.95}})
    pairs = [pair(index) for index in range(6)]
    rows, stats = select_pattern_pairs("denial", pairs, {"en": 3}, lambda row: "test_time", 1,
                                       excluded_articles={"https://x.example/0"})
    assert stats == {"pairs_en": 3, "available_en": 5}
    assert len(rows) == 6 and {row["label"] for row in rows} == {SUPPORTS, REFUTES}
    assert "https://x.example/0" not in {row["article"] for row in rows}


def test_paired_sets_defeat_claim_only_baselines_and_audit_leaks():
    rows = []
    for index in range(40):
        evidence = f"Report {index} says the dam is {index} metres tall"
        rows.append({"pair_id": f"p{index}", "claim": f"Dam {index} is tall", "evidence": evidence, "label": SUPPORTS,
                     "lang_group": "en", "origin": "x", "variant": "correction"})
        rows.append({"pair_id": f"p{index}", "claim": f"Dam {index} is short", "evidence": evidence, "label": REFUTES,
                     "lang_group": "en", "origin": "x", "variant": "original"})
    mix = [{"claim": f"text {index}", "evidence": f"text {index}", "label": (SUPPORTS, REFUTES, NEI)[index % 3]}
           for index in range(60)]
    report = set_baselines("denial", rows, mix, set(), {"cv_folds": 5, "tfidf": {"max_features": 1000, "C": 1.0}},
                           ["not"])
    # "tall" vs "short" is a word cue, which in-set cross-validation finds; the mix-trained model cannot.
    assert report["claim_only_cv_in_set"]["accuracy"] > 0.9
    assert report["claim_only_stage3b_mix"]["accuracy"] == pytest.approx(0.5, abs=0.2)
    assert report["majority"] == 0.5
    audit = leak_audit({"denial": rows}, {passage_hash(rows[0]["evidence"])}, {"dam 3 is tall"})
    assert audit["denial"] == {"rows": 80, "passage_in_training_or_dev": 2, "claim_in_training_or_dev": 1}


class FakeVerifier:
    def predict(self, claims, evidences):
        return [{SUPPORTS: 0.8, REFUTES: 0.1, NEI: 0.1} if "own" in evidence else
                {SUPPORTS: 0.1, REFUTES: 0.7, NEI: 0.2} if "risky" in evidence else
                {SUPPORTS: 0.1, REFUTES: 0.4, NEI: 0.5} for evidence in evidences]


def test_confident_verdict_rate_counts_verdicts_above_the_claim_threshold():
    rows = [{"pair_id": "a", "claim": "c", "evidence": "own", "label": SUPPORTS, "lang_group": "en", "half": "own_evidence"},
            {"pair_id": "a", "claim": "c", "evidence": "risky", "label": NEI, "lang_group": "en", "half": "same_topic_window"},
            {"pair_id": "b", "claim": "d", "evidence": "own", "label": SUPPORTS, "lang_group": "hi", "half": "own_evidence"},
            {"pair_id": "b", "claim": "d", "evidence": "calm", "label": NEI, "lang_group": "hi", "half": "same_topic_window"}]
    result = score_sets(FakeVerifier(), {"same_topic": rows}, threshold=0.6)["same_topic"]
    assert result["confident_verdict_rate_nei_half"] == 0.5
    assert result["confident_verdict_rate_nei_half_by_language"] == {"en": 1.0, "hi": 0.0}
    assert result["own_evidence_half"]["recall"][SUPPORTS] == 1.0


def test_negation_tags_mark_pairs_whose_correction_is_negated():
    from verifact.eval.challenge_sets import affirmative_pairs, tag_negation

    rows = [{"pair_id": "a", "claim": "The video is from Delhi", "label": REFUTES},
            {"pair_id": "a", "claim": "The video is not from Delhi", "label": SUPPORTS},
            {"pair_id": "b", "claim": "यह वीडियो दिल्ली का है", "label": REFUTES},
            {"pair_id": "b", "claim": "यह वीडियो ढाका का है", "label": SUPPORTS}]
    tagged = tag_negation(rows, ["not", "नहीं"])
    assert [row["correction_negated"] for row in tagged] == [True, True, False, False]
    assert {row["pair_id"] for row in affirmative_pairs(tagged)} == {"b"}


def test_same_story_rule_catches_similar_headlines_and_shared_media_ids():
    from verifact.eval.challenge_sets import headline_variants, media_ids, recheck_same_topic, same_story

    title_support = load_config("configs/factcheck_data.yaml")["title_support"]
    settings = {**CONFIG["same_topic"]}
    claim = "Video shows flood in Patna railway station"
    variants = headline_variants("Fact Check: Old video of flood in Patna railway station falsely shared as recent",
                                 title_support)
    assert variants[-1] == "Old video of flood in Patna railway station"
    donor = {"article_claim": "Bridge collapsed in Bhagalpur", "headlines": variants, "media": set()}
    assert same_story(claim, set(), donor, settings, set()) == "similar_headline"
    assert same_story(claim, set(), {**donor, "headlines": ["Cricket match in Ranchi"]}, settings, set()) is None
    assert media_ids(["see https://x.com/user_1/status/1234567890 and youtu.be/AbC_123-xy"]) == {"1234567890",
                                                                                               "AbC_123-xy"}
    shared = {**donor, "headlines": [], "media": {"1234567890"}}
    assert same_story(claim, {"1234567890"}, shared, settings, set()) == "shared_media_id"
    assert same_story(claim, {"1234567890"}, shared, {**settings, "same_story_checks": ["article_claim"]}, set()) is None
    rows = [{"id": "p-nei", "label": NEI, "claim": claim, "lang_group": "en", "claim_article": "a", "donor_article": "b"},
            {"id": "p-own", "label": SUPPORTS, "claim": claim, "lang_group": "en", "claim_article": "a"}]
    report = recheck_same_topic(rows, {}, {"b": {"headlines": variants, "media": set()}}, {"b": "Other rumour"},
                                settings, set())
    assert report["removed"] == 1 and report["by_reason"] == {"similar_headline": 1}
