"""Independent NLI for the fact-check corpus and a claim-only diagnostic."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from ..data.factcheck_reasoning import _pattern, _tokens, _topic_words, contains_negation, corrected_title
from ..labels import REFUTES, SUPPORTS
from .checkpoints import job_identity
from .training_data import claim_key

NLI_LABELS = {"contradiction", "entailment", "neutral"}
_MISSING = {"contradiction": 0.0, "entailment": 0.0, "neutral": 0.0, "skipped_too_long": True}
_CATEGORY_ORDER = {"conclusion": 3, "findings": 2, "body_reasoning": 1, "method_only": 0}


class IndependentScorer:
    """Score evidence as premise and the claim as hypothesis with pinned public weights."""

    def __init__(self, config: dict, cache: Path):
        name, revision = config["model"], config["revision"]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", name) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Independent NLI requires a public Hub model ID and a pinned commit SHA")
        if config.get("precision", "fp32") != "fp32":
            raise ValueError("The independent scorer uses FP32")
        self.config = config
        self.cache = cache
        self.model = self.tokenizer = None
        # max_length only decides which pairs are skipped (inputs are never
        # truncated), so it is not part of the score identity. Skipped pairs
        # are not cached, which lets a larger limit reuse every stored score.
        self.identity = job_identity({key: config.get(key) for key in ("model", "revision", "precision")})

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        cfg = self.config
        if cfg["device"] == "cpu":
            torch.set_num_threads(cfg["cpu_threads"])
        options = {"revision": cfg["revision"], "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"], **options)
        model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], **options).float().eval()
        self.labels = [model.config.id2label[index].casefold() for index in range(model.config.num_labels)]
        if set(self.labels) != NLI_LABELS or len(self.labels) != 3:
            raise ValueError("The pinned independent model must declare the three NLI labels")
        self.model = model.to(cfg["device"])
        self.torch = torch

    def score(self, pairs: list[tuple[str, str]], phase: str) -> list[dict]:
        if not pairs:
            return []
        keys = {pair: job_identity([self.identity, *pair]) for pair in dict.fromkeys(pairs)}
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache) as db:
            db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
            scores = {}
            pending = []
            for pair, key in keys.items():
                cached = db.execute("SELECT value FROM scores WHERE id=?", (key,)).fetchone()
                if cached:
                    scores[pair] = json.loads(cached[0])
                else:
                    pending.append(pair)
            print(f"Independent NLI {phase}: {len(pending)} new pairs, {len(scores)} cached",
                  file=sys.stderr, flush=True)
            if pending and self.model is None:
                self._load()
            encoded = self.tokenizer([pair[0] for pair in pending], [pair[1] for pair in pending],
                                     truncation=False, verbose=False) if pending else {}
            indices = sorted(range(len(pending)), key=lambda index: len(encoded["input_ids"][index]))
            batch_size = self.config["batch_size"]
            started = time.monotonic()  # pairs are sorted by length, so early batches run fastest
            for start in range(0, len(pending), batch_size):
                batch = indices[start:start + batch_size]
                bounded = [index for index in batch if len(encoded["input_ids"][index]) <= self.config["max_length"]]
                for index in batch:
                    scores[pending[index]] = dict(_MISSING)
                if bounded:
                    compact = [{key: values[index] for key, values in encoded.items()} for index in bounded]
                    inputs = self.tokenizer.pad(compact, return_tensors="pt").to(self.config["device"])
                    with self.torch.inference_mode():
                        probs = self.model(**inputs).logits.float().softmax(-1).cpu().tolist()
                    for index, probability in zip(bounded, probs):
                        scores[pending[index]] = dict(zip(self.labels, probability))
                db.executemany("INSERT OR REPLACE INTO scores VALUES (?,?)",
                               [(keys[pending[index]], json.dumps(scores[pending[index]])) for index in bounded])
                db.commit()
                done = min(start + batch_size, len(pending))
                first_thousand = done >= 1000 and done - len(batch) < 1000
                if start // batch_size % 10 == 9 or done == len(pending) or first_thousand:
                    rate = done / max(time.monotonic() - started, 1e-9)
                    print(f"Independent NLI {phase}: {done}/{len(pending)} at {rate:.1f} pairs/s, "
                          f"~{(len(pending) - done) / rate / 60:.0f} min left"
                          + (" (speed check after the first 1,000 pairs)" if first_thousand else ""),
                          file=sys.stderr, flush=True)
        return [scores[pair] for pair in pairs]


def copy_similarity(evidence: str, claim: str) -> float:
    """Highest token- or character-level similarity between the claim and the passage or any of its sentences."""
    hypothesis = _tokens(claim)
    if not hypothesis:
        return 1.0
    best = 0.0
    for text in [evidence, *re.split(r"(?<=[.!?।॥])\s+", evidence)]:
        premise = _tokens(text)
        if premise:
            best = max(best, SequenceMatcher(None, premise, hypothesis, autojunk=False).ratio(),
                       SequenceMatcher(None, " ".join(premise), " ".join(hypothesis), autojunk=False).ratio())
    return best


def merge_scores(source: Path, target: Path) -> int:
    """Copy scores computed elsewhere (e.g. on a Kaggle GPU) into the local cache; existing rows win."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as db:
        db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
        before = db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
        db.execute("ATTACH DATABASE ? AS incoming", (str(source),))
        db.execute("INSERT OR IGNORE INTO scores SELECT id, value FROM incoming.scores")
        db.commit()
        db.execute("DETACH DATABASE incoming")
        return db.execute("SELECT COUNT(*) FROM scores").fetchone()[0] - before


def candidate_rows(path: Path) -> list[dict]:
    """Review rows with evidence windows, from article_candidates.jsonl or article_progress.jsonl."""
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line from an interrupted download
            outcome = entry["outcome"]
            pair = outcome[2] if len(outcome) == 5 else outcome[0]
            if pair is not None:
                rows.setdefault(pair["id"], pair)
    return list(rows.values())


def near_copy(evidence: str, claim: str, threshold: float) -> bool:
    return copy_similarity(evidence, claim) >= threshold


def copy_similarity_sweep(rows: list[dict], thresholds: list[float]) -> dict:
    """How many SUPPORTS pairs a stricter correction near-copy threshold would remove."""
    values = [copy_similarity(row["evidence"], row["claim"]) for row in rows if row["label"] == SUPPORTS]
    return {"supports": len(values),
            "removed_at": {str(threshold): sum(value >= threshold for value in values) for threshold in thresholds}}


def _word_set(words: list[str]) -> set[str]:
    return {token for word in words for token in _tokens(word)}


def _stem(word: str) -> str:
    # A crude prefix match ("raised"/"raising", "photograph"/"photo"). It is
    # only a lexical safety net next to the NLI score, so leniency is fine.
    return word[:4] if len(word) >= 5 else word


def unsupported_share(evidence: str, hypothesis: str, stopwords: set[str]) -> float:
    """Share of the hypothesis's content words (numbers included) that the evidence never mentions."""
    def content(text):
        return {_stem(word) for word in _tokens(text)
                if word not in stopwords and (len(word) > 2 or word.isdecimal())}

    terms = content(hypothesis)
    return len(terms - content(evidence)) / len(terms) if terms else 1.0


def clean_correction(text: str, settings: dict) -> tuple[str | None, str | None]:
    """Turn a headline or article sentence into a standalone factual statement, or say why it can't be one.

    A SUPPORTS claim must be a checkable statement about the world. Verdicts
    ("the claim is false"), reports of the fact-checker's own process ("we
    found", "a keyword search did not yield") and sentences that depend on
    earlier context ("he said", "during that time") are not. Verdict words
    would also let a claim-only model spot corrections by vocabulary alone.
    """
    verdict = _word_set(settings["verdict_words"])
    separators = re.compile(settings["clause_separators"])
    viral_tail = re.compile(settings["viral_tail"], re.I)
    # Headlines often end in a verdict clause: "X is not from Delhi, viral claim false".
    while True:
        parts = separators.split(text.strip())
        if len(parts) < 2:
            break
        tail = parts[-1]
        if not (set(_tokens(tail)) & verdict or viral_tail.search(tail)):
            break
        text = text.strip()[:len(text.strip()) - len(tail)].rstrip(" ,;:|–—-")
    text = text.strip(" ,;:|–—-\"'“”‘’")
    # Discourse and inference openers ("In reality,", "This suggests that",
    # "इससे साफ होता है कि") point back at the article; the rest can stand alone.
    opener = _pattern(settings["strip_openers"]).match(text)
    if opener:
        text = text[opener.end():].lstrip(" ,:")
        text = text[:1].upper() + text[1:]
    words = _tokens(text)
    if not words:
        return None, "empty_after_cleaning"
    if set(words) & verdict:
        return None, "verdict_statement"
    joined = f" {' '.join(words)} "
    if (set(words) & _word_set(settings["first_person"]) or
            any(f" {' '.join(_tokens(name))} " in joined for name in settings["fact_checker_names"]) or
            _pattern(settings["process_patterns"]).search(text)):
        return None, "fact_checker_process"
    anaphora = _word_set(settings["anaphoric_openings"])
    # "In the video, he can be heard ..." : a pronoun before any name is introduced.
    if (words[0] in anaphora or set(words[:settings["early_pronoun_window"]]) & _word_set(settings["pronouns"])
            or _pattern(settings["context_patterns"]).search(text)):
        return None, "context_dependent"
    problem = missing_context(text, words, settings)
    if problem:
        return None, problem
    # Hindi is verb-final, so "... का है" is a complete sentence; a cut-off
    # Hindi sentence ends in a postposition instead (का/की/में/से ...).
    if words[-1] in _word_set(settings["dangling_endings"]):
        return None, "fragment"
    first = text.lstrip(" \"'“‘(")[:1]
    if first.isascii() and first.islower():
        return None, "lowercase_start"
    # No POS tagger offline: a statement needs an auxiliary, a common verb or
    # an English past-tense form. Headlines such as "Image of Maduro in DEA
    # custody" or "पुलिस की बर्बरता का दृश्य" are noun phrases.
    if not (set(words) & _word_set(settings["verb_cues"]) or
            any(word.isascii() and len(word) > 3 and word.endswith("ed") for word in words)):
        return None, "no_main_verb"
    return text, None


def missing_context(text: str, words: list[str], settings: dict) -> str | None:
    """Reject referents that only make sense inside the article ("this yatra", "इसी", "the turban").

    "This video" / "यह वीडियो" stays allowed: the viral item is exactly what the
    claim and the correction are about, so it is not missing context.
    """
    # "The video clearly shows that ..." describes what the article saw, not the fact itself.
    if _pattern(settings["inference_patterns"]).search(text):
        return "missing_context"
    media = _word_set(settings["media_nouns"])
    demonstratives = _word_set(settings["demonstratives"])
    for index, word in enumerate(words):
        if word in demonstratives:
            following = words[index + 1:index + 3]
            # Allow a short adjective in between: "this viral video", "इस वायरल वीडियो".
            if not set(following) & media:
                return "missing_context"
    if len(words) > 1 and words[0] == "the" and words[1] in _word_set(settings["generic_subjects"]):
        # "The turban worn by Akhilesh Yadav" names whose turban it is; "The turban was red" does not.
        if not re.match(r"\s*(?i:the)\s+\S+\s+(?:\S+\s+){0,2}(?:of|by|from)\s+[A-Z]", text):
            return "missing_context"
    return None


def incomplete_claim(text: str, settings: dict) -> bool:
    """A claim that ends in a comma, colon or dangling function word was cut off."""
    stripped = text.strip().rstrip("\"'“”‘’ ")
    words = _tokens(stripped)
    return not words or stripped[-1:] in {",", ":", ";", "-", "–", "—"} or words[-1] in _word_set(
        settings["dangling_endings"])


def _corrections(row: dict, config: dict, blocked_claim, rejected: Counter | None = None) -> list[tuple[str, str]]:
    rejected = Counter() if rejected is None else rejected
    settings = config["independent_nli"]["corrections"]
    distribution = re.compile(config["title_support"]["distribution_suffix"], re.I)
    raw = [("headline", row.get("article_title") or row.get("title", ""))]
    raw.extend(("conclusion", item) for item in row.get("conclusion_candidates", []))
    proposals = {}
    for source, item in raw:
        if distribution.search(item):
            # "Old video of X falsely shared as Y" minus its suffix is a noun
            # phrase ("Old video of X"), not a statement that can be true.
            rejected["distribution_headline"] += 1
            continue
        candidate = corrected_title(item, "", row["claim"], config["title_support"])
        if not candidate:
            continue
        candidate, problem = clean_correction(candidate, settings)
        if problem:
            rejected[problem] += 1
            continue
        # Preserve negation in the original proposal. A positive leading
        # assertion can also be scored independently of an appended contrast.
        short = re.split(r"\s*[,;–—]\s*(?:not|rather than|न कि)\s+", candidate, maxsplit=1, flags=re.I)
        candidates = [candidate]
        if len(short) == 2:
            candidates.append(short[0])
        for statement in candidates:
            checked = corrected_title(statement, "", row["claim"], config["title_support"])
            if checked and not blocked_claim(checked) and not clean_correction(checked, settings)[1]:
                proposals.setdefault(claim_key(checked), (checked, source))
    return list(proposals.values())[:config["independent_nli"]["max_corrections"]]


def screen_reviews(rows: list[dict], config: dict, scorer, blocked_claim):
    """Require every original label and every proposed correction to pass on its selected window."""
    cfg = config["independent_nli"]
    threshold = cfg["near_copy_similarity"]
    if not (0 < threshold <= 1 and 0 < cfg["correction_near_copy_similarity"] <= 1) or any(not 0.5 < cfg[key] <= 1
                                      for key in ("contradiction_threshold", "entailment_threshold")):
        raise ValueError("Invalid independent NLI or similarity threshold")
    repost = _pattern(cfg["attributed_repost_prefixes"])
    stopwords = set(config["articles"]["reasoning"]["topic_stopwords"])

    def grounded(window, hypothesis):
        terms = _topic_words(hypothesis, stopwords)
        # Short corrections may contain only a single concrete name or location.
        minimum = cfg["topic_anchors_long"] if len(terms) >= cfg["long_hypothesis_topic_terms"] else 1
        return len(terms & _topic_words(window, stopwords)) >= minimum

    original_jobs = []
    audit = {row["id"]: {"id": row["id"], "url": row["url"], "label": row["label"], "claim": row["claim"],
                          "windows": len(row["evidence_windows"]), "near_copy_windows": 0}
             for row in rows}
    for row in rows:
        if incomplete_claim(row["claim"], cfg["corrections"]):
            # ClaimReview text sometimes stops mid-quote ("Rajnath Singh said,").
            audit[row["id"]]["incomplete_claim"] = True
            continue
        for window in row["evidence_windows"]:
            if repost.search(window["text"]):
                log = audit[row["id"]]
                log["attributed_repost_windows"] = log.get("attributed_repost_windows", 0) + 1
            elif near_copy(window["text"], row["claim"], threshold):
                audit[row["id"]]["near_copy_windows"] += 1
            elif not grounded(window["text"], row["claim"]):
                log = audit[row["id"]]
                log["off_topic_original_windows"] = log.get("off_topic_original_windows", 0) + 1
            else:
                original_jobs.append((row, window))

    qualified = defaultdict(list)
    for (row, window), scores in zip(original_jobs, scorer.score(
        [(window["text"], row["claim"]) for row, window in original_jobs], "original claims"
    ), strict=True):
        key = "contradiction" if row["label"] == REFUTES else "entailment"
        log = audit[row["id"]]
        if scores.get("skipped_too_long"):
            log["overlength_original_windows"] = log.get("overlength_original_windows", 0) + 1
            continue
        log["best_original_score"] = max(log.get("best_original_score", 0), scores[key])
        if scores[key] >= cfg[f"{key}_threshold"]:
            qualified[row["id"]].append((window, scores))

    correction_jobs = []
    for row in rows:
        if row["label"] != REFUTES or not qualified[row["id"]]:
            continue
        rejected = Counter()
        proposals = [proposal for proposal in _corrections(row, config, blocked_claim, rejected)
                     if not repost.search(proposal[0])]
        log = audit[row["id"]]
        log["proposed_corrections"] = len(proposals)
        if rejected:
            log["rejected_corrections"] = dict(rejected)
        for window, original in qualified[row["id"]]:
            for text, source in proposals:
                if near_copy(window["text"], text, cfg["correction_near_copy_similarity"]):
                    log["near_copy_corrections"] = log.get("near_copy_corrections", 0) + 1
                    continue
                if not grounded(window["text"], text):
                    log["off_topic_corrections"] = log.get("off_topic_corrections", 0) + 1
                    continue
                # NLI models sometimes entail a hypothesis that adds names or
                # dates the passage never mentions. Require most of them to be there.
                if unsupported_share(window["text"], text, stopwords) > cfg["max_unsupported_share"]:
                    log["unsupported_corrections"] = log.get("unsupported_corrections", 0) + 1
                    continue
                correction_jobs.append((row["id"], window, original, text, source))

    options = defaultdict(list)
    markers = config["title_support"]["negation"]
    for (row_id, window, original, text, source), scores in zip(correction_jobs, scorer.score(
        [(window["text"], text) for _, window, _, text, _ in correction_jobs], "corrected claims"
    ), strict=True):
        log = audit[row_id]
        if scores.get("skipped_too_long"):
            log["overlength_corrections"] = log.get("overlength_corrections", 0) + 1
            continue
        log["best_correction_entailment"] = max(log.get("best_correction_entailment", 0), scores["entailment"])
        if scores["entailment"] >= cfg["entailment_threshold"]:
            options[row_id].append({"claim": text, "source": source, "window": window, "original": original,
                                    "corrected": scores, "negated": contains_negation(text, markers)})

    def confidence(option):
        return (_CATEGORY_ORDER[option["window"]["category"]],
                min(option["original"]["contradiction"], option["corrected"]["entailment"]),
                option["corrected"]["entailment"])

    kept, dropped = [], Counter()
    for row in rows:
        row = {**row}
        row_id = row["id"]
        log = audit[row_id]
        good = qualified[row_id]
        log["qualified_original_windows"] = len(good)
        if not good:
            reason = ("incomplete_original_claim" if log.get("incomplete_claim") else
                      "near_copy_original" if log["near_copy_windows"] == log["windows"] else
                      "no_safe_article_window" if sum(log.get(key, 0) for key in
                          ("near_copy_windows", "attributed_repost_windows", "off_topic_original_windows"))
                      == log["windows"] else "no_window_within_token_limit" if "best_original_score" not in log else
                      "no_contradiction" if row["label"] == REFUTES else "no_entailment_for_true_review")
            log["outcome"] = reason
            dropped[reason] += 1
            continue
        row.pop("evidence_windows")
        row.pop("conclusion_candidates", None)
        key = "contradiction" if row["label"] == REFUTES else "entailment"
        window, original = max(good, key=lambda pair: (_CATEGORY_ORDER[pair[0]["category"]], pair[1][key]))
        candidates = options[row_id]
        if candidates:
            unconstrained = max(candidates, key=confidence)
            candidates.sort(key=lambda option: (not option["negated"], *confidence(option)), reverse=True)
            preferred = candidates[0]
            window, original = preferred["window"], preferred["original"]
            row["nli_candidates"] = [option for option in candidates if option["window"]["text"] == window["text"]]
            row["unconstrained_negation"] = unconstrained["negated"]
            log["outcome"] = "qualified_contrastive"
            log["entailed_corrections"] = len(candidates)
            log["affirmative_corrections"] = sum(not option["negated"] for option in candidates)
            log["selected_correction"] = preferred["claim"]
            log["selected_correction_negated"] = preferred["negated"]
        elif row["label"] == SUPPORTS:
            log["outcome"] = "verified_true_review"
        else:
            log["outcome"] = ("refutes_only_no_proposed_correction" if not log["proposed_corrections"] else
                              "refutes_only_correction_over_token_limit" if log.get("overlength_corrections")
                              and "best_correction_entailment" not in log else
                              "refutes_only_ungrounded_correction" if (log.get("off_topic_corrections") or
                                                                       log.get("unsupported_corrections"))
                              and "best_correction_entailment" not in log else
                              "refutes_only_near_copy_correction" if "best_correction_entailment" not in log else
                              "refutes_only_no_entailed_correction")
        row.update(evidence=window["text"], evidence_section=window["category"],
                   nli_scores={"original": original}, nli_screened=True)
        log["selected_original_scores"] = original
        log["selected_evidence"] = window["text"]
        if candidates:
            log["preferred_correction_scores"] = preferred["corrected"]
        kept.append(row)
    return kept, list(audit.values()), dropped


def limit_negation(rows: list[dict], markers: list[str], gap: float, seed: int) -> tuple[list[dict], int]:
    """Keep REFUTES and cap only negated SUPPORTS in training."""
    import random

    supports = [row for row in rows if row["label"] == SUPPORTS]
    refutes = [row for row in rows if row["label"] == REFUTES]
    negated = [row for row in supports if contains_negation(row["claim"], markers)]
    ceiling = min(1.0, gap + sum(contains_negation(row["claim"], markers) for row in refutes) / max(1, len(refutes)))
    cap = len(negated) if ceiling == 1.0 else int(ceiling * (len(supports) - len(negated)) / (1 - ceiling) + 1e-9)
    removed = random.Random(seed).sample(negated, max(0, len(negated) - cap))
    ids = {row["id"] for row in removed}
    groups = {row["contrast_group_id"] for row in removed if row.get("contrast_group_id")}
    retained = []
    for row in rows:
        if row["id"] not in ids:
            row = dict(row)
            if row.get("contrast_group_id") in groups:
                row.pop("contrast_group_id")
            retained.append(row)
    return retained, len(ids)


def drop_near_copy_pairs(rows: list[dict], threshold: float) -> tuple[list[dict], int]:
    """Final guard: no output pair may have evidence that (in any sentence) copies its claim."""
    removed = {row["id"] for row in rows if near_copy(row["evidence"], row["claim"], threshold)}
    groups = {row.get("contrast_group_id") for row in rows if row["id"] in removed} - {None}
    kept = []
    for row in rows:
        if row["id"] in removed:
            continue
        if row.get("contrast_group_id") in groups:
            row = {key: value for key, value in row.items() if key != "contrast_group_id"}
        kept.append(row)
    return kept, len(removed)


def lexical_overlap_by_label(rows: list[dict], stopwords: set[str]) -> dict:
    """Mean share of claim content words found in the evidence, per label.

    If SUPPORTS claims overlapped their evidence far more than REFUTES claims,
    a model could learn "high overlap means SUPPORTS" without reading meaning.
    """
    result = {}
    for label in (SUPPORTS, REFUTES):
        values = [1 - unsupported_share(row["evidence"], row["claim"], stopwords)
                  for row in rows if row["label"] == label]
        result[label] = {"n": len(values), "mean": sum(values) / len(values) if values else None}
    return result


def _baseline_scores(labels: list[str], predictions) -> dict:
    """Accuracy and two-way macro-F1 next to the majority rate, so a baseline is read against chance."""
    from sklearn.metrics import f1_score

    predictions = list(predictions)
    accuracy = sum(label == guess for label, guess in zip(labels, predictions, strict=True)) / len(labels)
    majority = max(Counter(labels).values()) / len(labels)
    gold = Counter(labels)
    hits = Counter(label for label, guess in zip(labels, predictions) if label == guess)
    return {"n": len(labels), "accuracy": accuracy, "majority_rate": majority,
            "accuracy_minus_majority": accuracy - majority,
            "macro_f1": f1_score(labels, predictions, labels=[SUPPORTS, REFUTES], average="macro", zero_division=0),
            # Recall only for labels present in gold (X-Fact Hindi has no SUPPORTS).
            "recall": {label: hits[label] / gold[label] for label in (SUPPORTS, REFUTES) if gold[label]},
            "predicted_supports_share": sum(guess == SUPPORTS for guess in predictions) / len(labels),
            "predicted_refutes_rate": sum(guess == REFUTES for guess in predictions) / len(labels),
            "gold_refutes_rate": gold[REFUTES] / len(labels)}


def claim_only_baseline(splits: dict, settings: dict, names: tuple[str, ...] = ("test_time", "test_publisher")) -> dict:
    from ..baselines.tfidf import predict_tfidf, train_tfidf

    train = [{"claim": row["claim"], "label": row["label"]} for row in splits["train"]]
    if len({row["label"] for row in train}) != 2:
        return {"status": "insufficient_train_labels"}
    model = train_tfidf(train, mode="single", **settings)
    report = {"train_n": len(train)}
    for name in names:
        rows = [{"claim": row["claim"], "label": row["label"]} for row in splits[name]]
        report[name] = _baseline_scores([row["label"] for row in rows], predict_tfidf(model, rows, mode="single")
                                        ) if rows else {"n": 0}
    return report


def claim_overlap(row: dict, stopwords: set[str]) -> float:
    """Share of the claim's content words that the evidence also contains (0 = none, 1 = all)."""
    return 1 - unsupported_share(row["evidence"], row["claim"], stopwords)


def overlap_features(row: dict, stopwords: set[str]) -> list[float]:
    """Only how much claim and evidence share, never what they say.

    Claim coverage, Jaccard of the content-word sets and the copy similarity
    used by the near-copy filter. A model that does well on these alone has
    found a lexical shortcut rather than an inference.
    """
    def content(text):
        return {_stem(word) for word in _tokens(text)
                if word not in stopwords and (len(word) > 2 or word.isdecimal())}

    claim, evidence = content(row["claim"]), content(row["evidence"])
    jaccard = len(claim & evidence) / len(claim | evidence) if claim | evidence else 0.0
    return [claim_overlap(row, stopwords), jaccard, copy_similarity(row["evidence"], row["claim"])]


def overlap_bin_edges(rows: list[dict], stopwords: set[str], bins: int) -> list[float]:
    """Inner quantile edges of the pooled overlap; tied quantiles merge (many claims overlap fully)."""
    values = sorted(claim_overlap(row, stopwords) for row in rows)
    if not values:
        return []
    return sorted({values[min(len(values) - 1, len(values) * step // bins)] for step in range(1, bins)})


def _bin(value: float, edges: list[float]) -> int:
    import bisect

    return bisect.bisect_right(edges, value)


def overlap_histogram(rows: list[dict], stopwords: set[str], edges: list[float]) -> dict:
    """Per label: n, mean overlap and the share of rows in each overlap bin."""
    result = {}
    for label in (SUPPORTS, REFUTES):
        values = [claim_overlap(row, stopwords) for row in rows if row["label"] == label]
        counts = Counter(_bin(value, edges) for value in values)
        result[label] = {"n": len(values), "mean": sum(values) / len(values) if values else None,
                         "bin_shares": [counts[index] / len(values) if values else None
                                        for index in range(len(edges) + 1)]}
    return result


def match_overlap(rows: list[dict], stopwords: set[str], edges: list[float], refutes_share: float,
                  seed: int) -> tuple[list[dict], dict]:
    """Downsample within overlap bins so SUPPORTS and REFUTES share one overlap distribution.

    Without this, SUPPORTS evidence repeats more of its claim's words than
    REFUTES evidence does, so "high overlap means SUPPORTS" would score well.
    This replaces random label balancing: cells are (publisher, language,
    overlap bin). With r = refutes / supports, a cell keeps m = min(S, R / r)
    SUPPORTS and r * m REFUTES, the largest choice that has the requested
    ratio in every cell. The same ratio in every bin of a group means the two
    labels have the same overlap distribution there, and so overall too.
    REFUTES paired with a kept correction are taken first, so contrast pairs
    survive where possible. Groups with a single label are kept unchanged and
    reported, as balance_train does.
    """
    import random

    ratio = refutes_share / (1 - refutes_share)
    rng = random.Random(seed)
    groups = defaultdict(lambda: {SUPPORTS: [], REFUTES: []})
    for row in rows:
        groups[row["publisher_domain"], row["lang"]][row["label"]].append(row)
    keep, single_label = set(), []
    for (domain, lang), labels in sorted(groups.items()):
        if not labels[SUPPORTS] or not labels[REFUTES]:
            single_label.append({"publisher": domain, "language": lang,
                                 "labels": {label: len(labels[label]) for label in (REFUTES, SUPPORTS)}})
            keep.update(row["id"] for row in labels[SUPPORTS] + labels[REFUTES])
            continue
        cells = defaultdict(lambda: {SUPPORTS: [], REFUTES: []})
        for label in (SUPPORTS, REFUTES):
            for row in labels[label]:
                cells[_bin(claim_overlap(row, stopwords), edges)][label].append(row)
        for index in sorted(cells):
            supports, refutes = cells[index][SUPPORTS], cells[index][REFUTES]
            n_supports = min(len(supports), int(len(refutes) / ratio + 1e-9))
            n_refutes = min(len(refutes), round(n_supports * ratio + 1e-9))  # 0.6 / 0.4 is 1.4999...
            chosen = rng.sample(supports, n_supports)
            paired_ids = {row.get("contrast_group_id") for row in chosen} - {None}
            paired = [row for row in refutes if row.get("contrast_group_id") in paired_ids]
            rest = [row for row in refutes if row.get("contrast_group_id") not in paired_ids]
            picked = paired[:n_refutes] + rng.sample(rest, max(0, n_refutes - len(paired)))
            keep.update(row["id"] for row in chosen + picked)
    kept_groups = Counter(row.get("contrast_group_id") for row in rows if row["id"] in keep)
    result = []
    for row in rows:
        if row["id"] not in keep:
            continue
        if row.get("contrast_group_id") and kept_groups[row["contrast_group_id"]] < 2:
            row = {key: value for key, value in row.items() if key != "contrast_group_id"}
        result.append(row)
    removed = Counter(row["label"] for row in rows if row["id"] not in keep)
    return result, {"removed": {label: removed[label] for label in (SUPPORTS, REFUTES)},
                    "single_label_groups": single_label}


def overlap_only_baseline(train: list[dict], tests: dict, stopwords: set[str], shuffle_seed: int | None = None) -> dict:
    """Logistic regression on overlap features alone, scored against the majority rate.

    With shuffle_seed, each test set is also scored with evidence shuffled the
    same way as in the Stage 3 evidence-shuffle check.
    """
    from sklearn.linear_model import LogisticRegression

    from ..eval.evidence_diagnostics import shuffled_evidence

    if len({row["label"] for row in train}) != 2:
        return {"status": "insufficient_train_labels"}
    model = LogisticRegression(max_iter=1000).fit([overlap_features(row, stopwords) for row in train],
                                                   [row["label"] for row in train])
    report = {"train_n": len(train), "features": ["claim_coverage", "jaccard", "copy_similarity"]}
    def score(rows):
        return _baseline_scores([row["label"] for row in rows],
                                model.predict([overlap_features(row, stopwords) for row in rows]))

    for name, rows in tests.items():
        report[name] = score(rows) if rows else {"n": 0}
        if rows and shuffle_seed is not None:
            shuffled = [{**row, "evidence": text} for row, text in zip(rows, shuffled_evidence(rows, shuffle_seed))]
            report[name]["shuffled_evidence"] = score(shuffled)
    return report
