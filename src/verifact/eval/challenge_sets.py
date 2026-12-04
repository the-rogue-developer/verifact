"""Paired challenge sets for Task 1.4 (evaluation only, never trained on).

Four held-out diagnostics, one for each failure mode the debiasing data targets:

1. ``same_topic``: a claim with its own evidence (SUPPORTS or REFUTES) and the
   same claim with a window from a different article about the same people or
   event (NOT ENOUGH INFO). Stage 3b gives verdicts on such passages.
2. ``numbers``: a SUPPORTS pair whose number the evidence confirms, and a copy
   with that number changed (REFUTES). Some SUPPORTS rows write the same value
   another way ("50 lakh" for "5 million").
3. ``denial``: an original claim (REFUTES) and its corrected statement
   (SUPPORTS) on the same window, where the window denies the claim indirectly
   ("no such announcement was made").
4. ``repeat_debunk``: the same contrastive pair on a window that restates the
   claim and then rejects it.

Why paired: in every pair, the two rows share either the claim (set 1) or the
evidence (sets 2–4), and differ in label. A model that reads only the shared
side cannot separate them, so claim-only, evidence-only and overlap shortcuts
score near chance by construction. The build report checks this with
baselines trained on the Stage 3b mix, and with baselines cross-validated
inside each set, grouped by pair.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from ..data.debias_patterns import CueFinder, restates_then_debunks
from ..data.factcheck_reasoning import _topic_words, contains_negation
from ..data.numbers import find_numbers, perturb_claim, rewrite_claim, string_rule, value_rule
from ..experiments.factcheck_nli import (claim_overlap, copy_similarity, overlap_features, screen_reviews,
                                         unsupported_share)
from ..experiments.factcheck_rehearsal import _scores, article_key, overlap_distribution, passage_hash
from ..experiments.training_data import claim_key, claim_keys
from ..labels import NEI, REFUTES, SUPPORTS
from ..preprocess.langid import detect_language

SETS = ("same_topic", "numbers", "denial", "repeat_debunk")
TWO_WAY = frozenset({"numbers", "denial", "repeat_debunk"})


def language_group(text: str) -> str:
    """"hi" when the claim is written in Devanagari (incl. Hindi claims with English evidence), else "en"."""
    return "hi" if any("ऀ" <= char <= "ॿ" for char in text) else "en"


def _quota(total: int) -> dict[str, int]:
    return {SUPPORTS: total // 2, REFUTES: total - total // 2}


# ---------------------------------------------------------------- set 1: same-topic NEI

# URL IDs are ASCII, so an explicit class is used (never \w, see the Hindi tokenising rule).
_MEDIA_ID = re.compile(r"(?:x|twitter)\.com/[A-Za-z0-9_]+/status/(\d+)"
                       r"|youtube\.com/(?:watch\?v=|shorts/)([A-Za-z0-9_-]{6,})|youtu\.be/([A-Za-z0-9_-]{6,})"
                       r"|instagram\.com/(?:p|reel|reels)/([A-Za-z0-9_-]+)|facebook\.com/\S*?(\d{8,})", re.IGNORECASE)


def media_ids(texts: list[str]) -> set[str]:
    """Post and video IDs mentioned in an article's stored text (most embeds are not stored)."""
    return {next(group for group in match.groups() if group) for text in texts for match in _MEDIA_ID.finditer(text)}


def headline_variants(headline: str, title_support: dict) -> list[str]:
    """The headline as published and with "Fact check:" and "falsely shared as …" removed."""
    cleaned = re.sub(title_support["prefix"], "", headline.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(title_support["distribution_suffix"], "", cleaned, flags=re.IGNORECASE).strip(" :–—-")
    return [text for text in dict.fromkeys([headline.strip(), cleaned]) if text]


def article_meta(articles: list[dict], title_support: dict) -> dict[str, dict]:
    """Per article: its headline variants and the post/video IDs its stored text mentions."""
    return {article_key(row): {
        "headlines": headline_variants(row.get("article_title") or row.get("title") or "", title_support),
        "media": media_ids([row["claim"], row.get("article_title") or "", *row.get("conclusion_candidates", []),
                            *(window["text"] for window in row.get("evidence_windows", []))])}
        for row in articles}


def recheck_same_topic(rows: list[dict], claims: dict[str, dict], meta: dict[str, dict], article_claims: dict[str, str],
                       settings: dict, stopwords: set[str]) -> dict:
    """How many existing same-topic NEI rows the same-story rule would remove, and why (no rebuild)."""
    reasons = Counter()
    removed = []
    for row in rows:
        if row["label"] != NEI:
            continue
        donor = {"article_claim": article_claims.get(row["donor_article"], ""), **meta.get(row["donor_article"], {})}
        media = meta.get(row["claim_article"], {}).get("media", set())
        reason = same_story(row["claim"], media, donor, settings, stopwords)
        if reason:
            reasons[reason] += 1
            removed.append({"id": row["id"], "lang": row["lang_group"], "reason": reason})
    nei = sum(row["label"] == NEI for row in rows)
    return {"nei_rows": nei, "removed": len(removed), "removed_share": len(removed) / max(1, nei),
            "by_reason": dict(reasons), "by_language": dict(Counter(item["lang"] for item in removed)),
            "removed_ids": [item["id"] for item in removed]}


def same_story(claim: str, claim_media: set[str], donor: dict, settings: dict, stopwords: set[str]) -> str | None:
    """Why a donor article may check the same rumour as the claim, or None.

    Its own claim, or its headline (the corrected title), is similar to the claim; or it shares a post or
    video ID with the claim's article. A window from such an article can confirm or refute the claim, so
    it is not NEI.
    """
    checks = settings.get("same_story_checks", ["article_claim"])
    topics = _topic_words(claim, stopwords)
    for kind, check, texts in (("similar_article_claim", "article_claim", [donor["article_claim"]]),
                               ("similar_headline", "headline", donor.get("headlines", []))):
        if check not in checks:
            continue
        for text in texts:
            other = _topic_words(text, stopwords)
            jaccard = len(topics & other) / len(topics | other) if topics | other else 0.0
            if copy_similarity(text, claim) >= settings["max_claim_similarity"] or jaccard >= settings["max_topic_jaccard"]:
                return kind
    if "media_id" in checks and claim_media & donor.get("media", set()):
        return "shared_media_id"
    return None


def donor_candidates(claim: dict, index, settings: dict, stopwords: set[str]) -> list[dict]:
    """Windows from other articles about the same topic, closest in overlap to the claim's own evidence.

    A donor must come from another article, rank in the BM25 top ``bm25_top_k`` after filtering, share
    at least ``min_shared_topics`` topic words with the claim, and belong to an article whose own claim
    is not (nearly) the same claim: two fact-checks of one rumour would make the window relevant.
    """
    bm25, by_id = index
    own_article, own_hash = article_key(claim), passage_hash(claim["evidence"])
    topics = _topic_words(claim["claim"], stopwords)
    own = claim_overlap(claim, stopwords)
    kept = []
    for pid, _ in bm25.search(claim["claim"], k=settings["bm25_candidates"]):
        donor = by_id[pid]
        if donor["article"] == own_article or donor["hash"] == own_hash:
            continue
        if (same_story(claim["claim"], claim.get("media", set()), donor, settings, stopwords)
                or len(topics & _topic_words(donor["text"], stopwords)) < settings["min_shared_topics"]):
            continue
        overlap = claim_overlap({"claim": claim["claim"], "evidence": donor["text"]}, stopwords)
        kept.append({**donor, "bm25_rank": len(kept) + 1, "overlap": overlap, "gap": abs(overlap - own)})
        if len(kept) >= settings["bm25_top_k"]:
            break
    close = [donor for donor in kept if donor["gap"] <= settings["overlap_tolerance"]]
    return sorted(close, key=lambda donor: (donor["gap"], donor["bm25_rank"]))[:settings["candidates_per_claim"]]


def same_topic_pairs(claims: list[dict], donors: list[dict], scorer, settings: dict, stopwords: set[str],
                     seed: int) -> tuple[list[dict], dict]:
    """Pair each chosen claim's own row with an NLI-neutral same-topic window from another article."""
    from ..retrieval.bm25 import BM25Retriever

    rng = random.Random(seed)
    indexes = {}
    for lang in settings["pairs"]:
        pool = [donor for donor in donors if donor["lang_group"] == lang]
        if pool:
            indexes[lang] = (BM25Retriever(pool), {donor["id"]: donor for donor in pool})
    queues = defaultdict(list)
    for claim in sorted(claims, key=lambda row: row["id"]):
        queues[language_group(claim["claim"]), claim["label"]].append(claim)
    for queue in queues.values():
        rng.shuffle(queue)

    rows, stats = [], Counter()
    used_articles, used_donors = set(), set()
    for lang, total in settings["pairs"].items():
        for label, wanted in _quota(total).items():
            queue, position, made = queues[lang, label], 0, 0
            while made < wanted and position < len(queue) and lang in indexes:
                chunk = queue[position:position + settings["chunk"]]
                position += len(chunk)
                jobs = []
                for claim in chunk:
                    if article_key(claim) in used_articles:
                        continue
                    candidates = donor_candidates(claim, indexes[lang], settings, stopwords)
                    stats["claims_without_close_donor"] += not candidates
                    jobs.extend((claim, donor) for donor in candidates)
                scores = scorer.score([(donor["text"], claim["claim"]) for claim, donor in jobs],
                                      f"same-topic {lang} {label}")
                passing = defaultdict(list)
                for (claim, donor), score in zip(jobs, scores, strict=True):
                    stats["nli_scored"] += 1
                    if not score.get("skipped_too_long") and score["neutral"] >= settings["neutral_min"]:
                        passing[claim["id"]].append((donor, score))
                        stats["nli_neutral"] += 1
                for claim in chunk:
                    if made >= wanted:
                        break
                    if article_key(claim) in used_articles:
                        continue
                    choice = next(((donor, score) for donor, score in passing.get(claim["id"], [])
                                   if donor["id"] not in used_donors), None)
                    if choice is None:
                        continue
                    donor, score = choice
                    used_articles.add(article_key(claim))
                    used_donors.add(donor["id"])
                    pair_id = f"same_topic-{claim['id']}"
                    common = {"set": "same_topic", "pair_id": pair_id, "claim": claim["claim"], "lang": claim["lang"],
                              "lang_group": lang, "claim_article": article_key(claim),
                              "publisher_domain": claim.get("publisher_domain"), "origin": claim["origin"]}
                    rows.append({**common, "id": f"{pair_id}-own", "evidence": claim["evidence"], "label": label,
                                 "half": "own_evidence", "source_row": claim["id"]})
                    rows.append({**common, "id": f"{pair_id}-nei", "evidence": donor["text"], "label": NEI,
                                 "half": "same_topic_window", "donor_article": donor["article"],
                                 "donor_category": donor["category"], "bm25_rank": donor["bm25_rank"],
                                 "overlap_gap": round(donor["gap"], 4), "nli_scores": score})
                    made += 1
            stats[f"pairs_{lang}_{label}"] = made
    return rows, dict(stats)


# ---------------------------------------------------------------- set 2: numbers and dates

def numeric_pairs(sources: list[dict], settings: dict, seed: int) -> tuple[list[dict], dict]:
    """SUPPORTS rows with an evidence-confirmed number, each paired with a perturbed REFUTES copy."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for row in sorted(sources, key=lambda row: row["id"]):
        pools[language_group(row["claim"])].append(row)
    rows, stats = [], Counter()
    for lang, total in settings["pairs"].items():
        pool = pools[lang]
        rng.shuffle(pool)
        candidates, seen = [], set()
        for row in pool:
            if claim_key(row["claim"]) in seen:
                continue
            perturbed = perturb_claim(row["claim"], row["evidence"], rng, settings)
            if perturbed is None:
                stats[f"no_perturbable_number_{lang}"] += 1
                continue
            seen.add(claim_key(row["claim"]))
            candidates.append((row, perturbed, rewrite_claim(row["claim"], row["evidence"], rng, settings)))
        # The share applies to the pairs actually built: a short pool (Hindi) must not become mostly rewrites.
        want_rewrites = round(min(total, len(candidates)) * settings["rewrite_share"])
        rewritten = [item for item in candidates if item[2]][:want_rewrites]
        chosen_ids = {item[0]["id"] for item in rewritten}
        plain = [item for item in candidates if item[0]["id"] not in chosen_ids][:total - len(rewritten)]
        for row, perturbed, rewrite in [*((*item[:2], item[2]) for item in rewritten),
                                         *((*item[:2], None) for item in plain)]:
            pair_id = f"numbers-{row['id']}"
            common = {"set": "numbers", "pair_id": pair_id, "evidence": row["evidence"], "lang": row["lang"],
                      "lang_group": lang, "origin": row["origin"], "source_row": row["id"],
                      "publisher_domain": row.get("publisher_domain")}
            rows.append({**common, "id": f"{pair_id}-s", "label": SUPPORTS,
                         "claim": rewrite["claim"] if rewrite else row["claim"],
                         "variant": f"rewritten_{rewrite['rewrite_kind']}" if rewrite else "original",
                         **({"rewrite": rewrite} if rewrite else {})})
            rows.append({**common, "id": f"{pair_id}-r", "label": REFUTES, "claim": perturbed["claim"],
                         "variant": f"perturbed_{perturbed['number_kind']}", "perturbation": perturbed})
        stats[f"pairs_{lang}"] = len(rewritten) + len(plain)
        stats[f"rewritten_{lang}"] = len(rewritten)
        stats[f"candidates_{lang}"] = len(candidates)
    return rows, dict(stats)


# ---------------------------------------------------------------- sets 3 and 4: contrastive pattern pairs

def pattern_filters(settings: dict, stopwords: set[str]) -> dict:
    """Window tests for sets 3 and 4. A denial window that also restates-then-debunks belongs to set 4."""
    denial = CueFinder(settings["denial"]["patterns"])
    repeat = settings["repeat_debunk"]
    # An indirect denial after the restatement ("Police denied the claims") also rejects it.
    debunk = CueFinder([*repeat["debunk"], *settings["denial"]["patterns"]])
    contrast = CueFinder(repeat["contrast"])

    def coverage(sentence: str, claim: str) -> float:
        return 1 - unsupported_share(sentence, claim, stopwords)

    def is_repeat(claim: str, window: str) -> bool:
        return restates_then_debunks(window, claim, coverage, debunk, contrast, repeat["min_coverage"]) is not None

    return {"repeat_debunk": is_repeat,
            "denial": lambda claim, window: denial(window) and not is_repeat(claim, window),
            "denial_finder": denial}


def contrastive_pattern_pairs(rows: list[dict], collection_config: dict, scorer, blocked_claim,
                              window_filter) -> tuple[list[tuple[dict, dict]], dict]:
    """Run the Task 1.3 contrastive screen on the windows that pass ``window_filter``.

    The screen keeps a window only if the independent NLI contradicts the original claim on it, and a
    corrected statement only if the NLI entails it on the SAME window and it passes the near-copy and
    claim-quality rules. Both rows of a pair therefore share one window and differ only in the claim.
    """
    filtered = []
    for row in rows:
        if row["label"] != REFUTES:
            continue
        windows = [window for window in row["evidence_windows"] if window_filter(row["claim"], window["text"])]
        if windows:
            filtered.append({**row, "evidence_windows": windows})
    kept, audit, _ = screen_reviews(filtered, collection_config, scorer, blocked_claim)
    pairs = []
    for row in kept:
        option = next((option for option in row.get("nli_candidates", []) if not blocked_claim(option["claim"])), None)
        if option is not None:
            pairs.append((row, option))
    return pairs, {"articles_with_pattern_windows": len(filtered),
                   "outcomes": dict(Counter(entry.get("outcome") for entry in audit)), "pairs": len(pairs)}


def select_pattern_pairs(name: str, pairs: list[tuple[dict, dict]], totals: dict, origin_of, seed: int,
                         excluded_articles: set[str]) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    by_lang = defaultdict(list)
    for row, option in sorted(pairs, key=lambda item: item[0]["id"]):
        if article_key(row) not in excluded_articles:
            by_lang[language_group(row["claim"])].append((row, option))
    rows, stats = [], {}
    for lang, total in totals.items():
        pool = by_lang[lang]
        rng.shuffle(pool)
        chosen = pool[:total]
        stats[f"pairs_{lang}"] = len(chosen)
        stats[f"available_{lang}"] = len(pool)
        for row, option in chosen:
            pair_id = f"{name}-{row['id']}"
            common = {"set": name, "pair_id": pair_id, "evidence": row["evidence"], "lang_group": lang,
                      "article": article_key(row), "publisher_domain": row.get("publisher_domain"),
                      "origin": origin_of(row), "evidence_section": row.get("evidence_section")}
            rows.append({**common, "id": f"{pair_id}-orig", "claim": row["claim"], "label": REFUTES,
                         "lang": row["lang"], "variant": "original", "nli_scores": row["nli_scores"]["original"]})
            rows.append({**common, "id": f"{pair_id}-corr", "claim": option["claim"], "label": SUPPORTS,
                         "lang": detect_language(option["claim"]), "variant": "correction",
                         "correction_source": option["source"], "nli_scores": option["corrected"]})
    return rows, stats


def tag_negation(rows: list[dict], markers: list[str]) -> list[dict]:
    """Mark each pair whose corrected statement contains a negation ("X is not from Y").

    Corrections are often negated while original claims almost never are, so the claim alone gives the
    label away on those pairs. Pairs with an affirmative correction are the subset where it does not.
    """
    negated = {row["pair_id"]: contains_negation(row["claim"], markers) for row in rows if row["label"] == SUPPORTS}
    return [{**row, "correction_negated": negated[row["pair_id"]]} for row in rows]


def affirmative_pairs(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("correction_negated") is False]


# ---------------------------------------------------------------- audits and baselines

def leak_audit(sets: dict[str, list[dict]], forbidden_passages: set[str], forbidden_claims: set[str]) -> dict:
    """Rows whose evidence or claim also occurs in training or dev data. Every count must be 0."""
    return {name: {"rows": len(rows),
                   "passage_in_training_or_dev": sum(passage_hash(row["evidence"]) in forbidden_passages
                                                     for row in rows),
                   "claim_in_training_or_dev": sum(bool(claim_keys(row) & forbidden_claims) for row in rows)}
            for name, rows in sets.items()}


def balance(rows: list[dict], stopwords: set[str]) -> dict:
    return {"rows": len(rows), "pairs": len({row["pair_id"] for row in rows}),
            "labels": dict(Counter(row["label"] for row in rows)),
            "languages": {lang: dict(Counter(row["label"] for row in rows if row["lang_group"] == lang))
                          for lang in sorted({row["lang_group"] for row in rows})},
            "origins": dict(Counter(row["origin"] for row in rows)),
            "variants": dict(Counter(row.get("variant") or row.get("half") for row in rows)),
            "overlap": overlap_distribution(rows, stopwords)}


def _predict(model, features, labels: tuple[str, ...]) -> list[str]:
    """Argmax over the allowed labels only (2-way sets ignore an NEI column)."""
    probabilities = model.predict_proba(features)
    columns = [list(model.classes_).index(label) for label in labels if label in model.classes_]
    names = [model.classes_[column] for column in columns]
    return [names[max(range(len(columns)), key=lambda i: row[columns[i]])] for row in probabilities]


def _claim_model(rows: list[dict], settings: dict):
    from ..baselines.tfidf import build_model

    model = build_model(**settings)
    return model.fit([row["claim"] for row in rows], [row["label"] for row in rows])


def _overlap_model(rows: list[dict], stopwords: set[str]):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=2000).fit([overlap_features(row, stopwords) for row in rows],
                                                  [row["label"] for row in rows])


def set_baselines(name: str, rows: list[dict], mix: list[dict], stopwords: set[str], settings: dict,
                  negation_markers: list[str]) -> dict:
    """Shortcut baselines: trained on the Stage 3b mix, and cross-validated inside the set by pair."""
    from sklearn.model_selection import GroupKFold

    labels = (SUPPORTS, REFUTES) if name in TWO_WAY else (SUPPORTS, REFUTES, NEI)
    gold = [row["label"] for row in rows]
    claim_mix = _claim_model(mix, settings["tfidf"])
    overlap_mix = _overlap_model(mix, stopwords)
    features = [overlap_features(row, stopwords) for row in rows]
    report = {
        "majority": max(Counter(gold).values()) / len(gold),
        "claim_only_stage3b_mix": _scores(gold, _predict(claim_mix, [row["claim"] for row in rows], labels)),
        "overlap_only_stage3b_mix": _scores(gold, _predict(overlap_mix, features, labels)),
    }
    groups = [row["pair_id"] for row in rows]
    folds = GroupKFold(n_splits=min(settings["cv_folds"], len(set(groups))))
    claim_cv, overlap_cv = [None] * len(rows), [None] * len(rows)
    for train, test in folds.split(rows, gold, groups):
        part = [rows[index] for index in train]
        claim_model = _claim_model(part, settings["tfidf"])
        overlap_model = _overlap_model(part, stopwords)
        for index, guess in zip(test, _predict(claim_model, [rows[i]["claim"] for i in test], labels)):
            claim_cv[index] = guess
        for index, guess in zip(test, _predict(overlap_model, [features[i] for i in test], labels)):
            overlap_cv[index] = guess
    report["claim_only_cv_in_set"] = _scores(gold, claim_cv)
    report["overlap_only_cv_in_set"] = _scores(gold, overlap_cv)
    if name == "numbers":
        report["contains_number"] = _scores(gold, [REFUTES if find_numbers(row["claim"]) else SUPPORTS
                                                   for row in rows])
        for rule_name, rule in (("number_string_rule", string_rule), ("number_value_rule", value_rule)):
            guesses = [rule(row["claim"], row["evidence"]) for row in rows]
            report[rule_name] = {**_scores(gold, guesses), "accuracy_by_variant": {
                variant: sum(guess == row["label"] for row, guess in zip(rows, guesses) if row["variant"] == variant)
                / sum(row["variant"] == variant for row in rows)
                for variant in sorted({row["variant"] for row in rows})}}
    if name in {"denial", "repeat_debunk"}:
        def negation_report(subset: list[dict]) -> dict:
            flags = [contains_negation(row["claim"], negation_markers) for row in subset]
            labels_ = [row["label"] for row in subset]
            return {"negated_claim_share": {label: sum(flag for flag, row in zip(flags, subset) if row["label"] == label)
                                            / max(1, labels_.count(label)) for label in (SUPPORTS, REFUTES)},
                    "negation_rule": _scores(labels_, [SUPPORTS if flag else REFUTES for flag in flags])}

        report.update(negation_report(rows))
        subset = affirmative_pairs(rows)
        if subset:
            report["affirmative_correction_pairs"] = {
                "pairs": len({row["pair_id"] for row in subset}), **negation_report(subset),
                "claim_only_stage3b_mix": _scores([row["label"] for row in subset],
                                                  _predict(claim_mix, [row["claim"] for row in subset], labels)),
                "overlap_only_stage3b_mix": _scores([row["label"] for row in subset], _predict(
                    overlap_mix, [overlap_features(row, stopwords) for row in subset], labels))}
    return report


# ---------------------------------------------------------------- scoring a verifier

def score_sets(verifier, sets: dict[str, list[dict]], threshold: float) -> dict:
    """Metrics per set; for same_topic also the confident-verdict rate on its NEI half."""
    result = {}
    for name, rows in sets.items():
        probabilities = verifier.predict([row["claim"] for row in rows], [row["evidence"] for row in rows])
        predicted = [max(probs, key=probs.get) for probs in probabilities]
        gold = [row["label"] for row in rows]
        entry = {**_scores(gold, predicted), "predicted": dict(Counter(predicted)),
                 "predicted_nei_rate": sum(label == NEI for label in predicted) / len(rows)}
        entry["by_language"] = {}
        for lang in sorted({row["lang_group"] for row in rows}):
            index = [i for i, row in enumerate(rows) if row["lang_group"] == lang]
            entry["by_language"][lang] = _scores([gold[i] for i in index], [predicted[i] for i in index])
        if name in TWO_WAY:
            entry["two_way"] = _scores(gold, [max((SUPPORTS, REFUTES), key=probs.get) for probs in probabilities])
        affirmative = [i for i, row in enumerate(rows) if row.get("correction_negated") is False]
        if affirmative:  # pairs whose correction is not negated: the claim alone no longer gives the label away
            entry["affirmative_correction_pairs"] = {
                "pairs": len({rows[i]["pair_id"] for i in affirmative}),
                **_scores([gold[i] for i in affirmative], [predicted[i] for i in affirmative])}
        variants = sorted({row.get("variant") or row.get("half") for row in rows})
        entry["accuracy_by_variant"] = {
            variant: sum(predicted[i] == gold[i] for i, row in enumerate(rows) if (row.get("variant") or row.get("half")) == variant)
            / sum((row.get("variant") or row.get("half")) == variant for row in rows) for variant in variants}
        if name == "same_topic":
            nei = [i for i, row in enumerate(rows) if row["label"] == NEI]
            own = [i for i, row in enumerate(rows) if row["label"] != NEI]
            entry["confident_verdict_rate_nei_half"] = sum(
                predicted[i] != NEI and probabilities[i][predicted[i]] >= threshold for i in nei) / len(nei)
            entry["confident_verdict_rate_nei_half_by_language"] = {
                lang: sum(predicted[i] != NEI and probabilities[i][predicted[i]] >= threshold for i in nei
                          if rows[i]["lang_group"] == lang) / max(1, sum(rows[i]["lang_group"] == lang for i in nei))
                for lang in sorted({rows[i]["lang_group"] for i in nei})}
            entry["own_evidence_half"] = _scores([gold[i] for i in own], [predicted[i] for i in own])
        result[name] = entry
    return result


def spotcheck_rows(sets: dict[str, list[dict]], sizes: dict[str, int], seed: int) -> list[dict]:
    """Rows for the manual label check: set 1 NEI rows; whole pairs for sets 3 and 4."""
    rng = random.Random(seed)
    questions = {"same_topic": "Is the claim unverifiable from this passage (NOT ENOUGH INFO)?",
                 "denial": "Is the label right for this claim, given only this passage?",
                 "repeat_debunk": "Is the label right for this claim, given only this passage?"}
    picked = []
    for name, size in sizes.items():
        rows = sets[name]
        if name == "same_topic":
            pool = sorted((row for row in rows if row["label"] == NEI), key=lambda row: row["id"])
            chosen = rng.sample(pool, min(size, len(pool)))
        else:
            pair_ids = sorted({row["pair_id"] for row in rows})
            keep = set(rng.sample(pair_ids, min(size // 2, len(pair_ids))))
            chosen = [row for row in rows if row["pair_id"] in keep]
        picked.extend({"set": name, "id": row["id"], "pair_id": row["pair_id"], "lang": row["lang_group"],
                       "proposed_label": row["label"], "claim": row["claim"], "evidence": row["evidence"],
                       "question": questions[name], "correct (yes/no)": "", "note": ""}
                      for row in sorted(chosen, key=lambda row: row["id"]))
    return picked
