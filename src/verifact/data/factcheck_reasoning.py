"""Select publisher reasoning blocks and screen corrected-title candidates."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from ..preprocess.langid import detect_language


class ArticleRejected(Exception):
    """A short, safe-to-report reason for excluding a review."""


def _text(node):
    text = "".join(char for char in node.get_text(" ", strip=True) if unicodedata.category(char) != "Cf")
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    # Treat combining marks as part of Hindi words, including vowel signs and nukta.
    words = []
    word = ""
    for char in unicodedata.normalize("NFC", text).casefold():
        if unicodedata.category(char) == "Cf":
            continue
        if char.isalnum() or (word and unicodedata.category(char).startswith("M")):
            word += char
        elif word:
            words.append(word)
            word = ""
    if word:
        words.append(word)
    return words


def _pattern(parts: list[str]) -> re.Pattern:
    return re.compile("|".join(f"(?:{part})" for part in parts), re.IGNORECASE)


def _candidate_sentences(body, rules: dict, policy: dict, rejected: Counter):
    findings = _pattern([*policy.get("findings", []), *rules["findings"]])
    claim = _pattern(rules["claim_headings"])
    stop = _pattern(rules["end_headings"])
    headlines = _pattern(rules["linked_headlines"])
    section = "unmarked"
    for node in body.select(policy.get("block_selector", "h2,h3,h4,h5,h6,p,li")):
        if node.name in {"li", "p"} and node.select_one("p,li"):
            continue
        text = _text(node)
        if not text:
            continue
        if (headlines.match(text) or any(_text(link) == text for link in node.select("a[href]"))
                or node.find_parent("a", href=True)):
            rejected["headline_or_link_text"] += 1
            continue
        is_heading = node.name in {"h2", "h3", "h4", "h5", "h6"}
        mark = findings.match(text)
        if mark:
            section = ("conclusion" if re.search(r"conclusion|sum|conclude|निष्कर्ष|कुल मिलाकर", mark[0], re.I)
                       else "findings")
            text = text[mark.end():].lstrip(" :–—-")
        elif claim.match(text):
            section = "claim"
            continue
        elif stop.match(text):
            section = "appendix"
            continue
        elif is_heading:
            if section in {"claim", "appendix"}:
                section = "unmarked"
            continue

        if text and section not in {"claim", "appendix"}:
            yield section, re.split(r"(?<=[.!?।॥])\s+", text)


def _topic_words(text: str, stopwords: set[str]) -> set[str]:
    return {word for word in _tokens(text) if len(word) > 2 and not word.isdecimal() and word not in stopwords}


def select_reasoning(soup, claim: str, policy: dict, config: dict) -> dict:
    rules = config["reasoning"]
    rumour = _pattern(rules["rumour"])
    boilerplate = _pattern(rules["boilerplate"])
    corrective = _pattern(rules["corrective"])
    methods = _pattern(rules["methods"])
    method_openings = _pattern(rules["method_openings"])
    stopwords = set(rules["topic_stopwords"])
    claim_terms = set(_tokens(claim))
    topic = _topic_words(claim, stopwords)
    saw_body = False
    rejected = Counter()
    rank = {"method_only": 0, "body_reasoning": 1, "findings": 2, "conclusion": 3}

    for selector in policy["body_selectors"]:
        candidates, corrections = [], []
        for body in soup.select(selector):
            if not body.select_one(policy.get("block_selector", "h2,h3,h4,h5,h6,p,li")):
                continue
            saw_body = True
            for section, sentences in _candidate_sentences(body, rules, policy, rejected):
                accepted = []
                for text in sentences:
                    words = _tokens(text)
                    terms = set(words)
                    novel = terms - claim_terms
                    overlap = len(terms & claim_terms) / max(1, len(terms))
                    correction = bool(corrective.search(text))
                    sourcing = bool(methods.search(text))
                    if (boilerplate.search(text) or
                            any(text.casefold().startswith(prefix) for prefix in config["skip_prefixes"])):
                        rejected["boilerplate_evidence"] += 1
                    elif rumour.search(text) or (overlap >= rules["restatement_overlap"]
                                                 and not (correction or sourcing)):
                        rejected["claim_restatement"] += 1
                    elif len(words) < config["min_paragraph_words"] or len(novel) < rules["min_new_tokens"]:
                        rejected["reasoning_too_short"] += 1
                        if section == "conclusion" and len(words) >= config["title_support_min_words"]:
                            corrections.append(text)
                    elif section == "unmarked" and not (correction or sourcing):
                        rejected["unmarked_without_reasoning"] += 1
                    else:
                        category = ("method_only" if method_openings.search(text) and not correction else
                                    "body_reasoning" if section == "unmarked" else section)
                        accepted.append((text, category))
                        if section == "conclusion" and category != "method_only":
                            corrections.append(text)

                for start, (_, category) in enumerate(accepted):
                    window = []
                    for text, next_category in accepted[start:]:
                        if (category != "method_only" and next_category == "method_only") or (
                            len(" ".join([*window, text]).split()) > config["max_passage_words"]
                        ):
                            break
                        window.append(text)
                    if not window:
                        rejected["reasoning_too_long"] += 1
                        continue
                    passage = " ".join(window)
                    topic_matches = len(topic & _topic_words(passage, stopwords))
                    if topic_matches < rules["min_topic_matches"]:
                        rejected["off_topic"] += 1
                        continue
                    signals = int(bool(corrective.search(passage))) + int(bool(methods.search(passage)))
                    novel_count = len(set(_tokens(passage)) - claim_terms)
                    if not signals and ((section == "findings" and not any(char.isdigit() for char in passage))
                                        or (section == "conclusion" and novel_count < rules["conclusion_new_tokens"])):
                        rejected["no_corrective_detail"] += 1
                        continue
                    candidates.append(((rank[category], signals, topic_matches, min(novel_count, 30)),
                                       passage, category))
        if candidates:
            _, passage, category = max(candidates, key=lambda row: row[0])
            return {"evidence": passage, "evidence_section": category, "extraction_counts": dict(rejected),
                    "conclusion_candidates": list(dict.fromkeys(corrections))}
    if not saw_body:
        reason = "no_article_body"
    elif rejected["off_topic"]:
        reason = "off_topic_evidence"
    elif rejected["claim_restatement"] and not (rejected["no_corrective_detail"] or
                                                 rejected["unmarked_without_reasoning"]):
        reason = "claim_restatement"
    else:
        reason = "no_corrective_detail" if rejected else "no_reasoning_section"
    raise ArticleRejected(reason)


def corrected_title(title: str, evidence: str, claim: str, config: dict) -> str | None:
    """Screen editorial corrections for manual contrastive-pair review."""
    title = re.sub(config["prefix"], "", title.strip(), flags=re.I)
    title = re.sub(config["distribution_suffix"], "", title, flags=re.I).strip(" :–—-")
    if not title or any(char in title for char in ("?", "？")) or _pattern(config["labels_only"]).fullmatch(title):
        return None
    words = _tokens(title)
    original_words = _tokens(claim)
    if len(words) < config["min_words"] or words == original_words:
        return None
    # A factual headline can still refer back to the claim. Reject it when
    # the supposed correction is effectively a copy of the chosen passage.
    similarity = SequenceMatcher(None, words, _tokens(evidence), autojunk=False).ratio()
    if similarity >= config["near_copy_similarity"]:
        return None
    return title


def contains_negation(text: str, markers: list[str]) -> bool:
    words = _tokens(text)
    normal = " ".join(words)
    padded = f" {normal} "
    return any(f" {' '.join(_tokens(marker))} " in padded for marker in markers)



def candidate_reasoning(soup, claim: str, policy: dict, config: dict, settings: dict) -> dict:
    """Retain distinct windows for the independent NLI screen."""
    rules = config["reasoning"]
    rejected = Counter()
    rumour = _pattern(rules["rumour"])
    boilerplate = _pattern(rules["boilerplate"])
    method = _pattern(rules["method_openings"])
    corrective = _pattern(rules["corrective"])
    stopwords = set(rules["topic_stopwords"])
    claim_topics = _topic_words(claim, stopwords)
    prefixes = tuple(config["skip_prefixes"])
    for selector in policy["body_selectors"]:
        windows = defaultdict(dict)
        statements = {}
        for body in soup.select(selector):
            for section, sentences in _candidate_sentences(body, rules, policy, rejected):
                category = "body_reasoning" if section == "unmarked" else section
                clean = []
                for sentence in sentences:
                    if (boilerplate.search(sentence) or sentence.casefold().startswith(prefixes)
                            or rumour.search(sentence)):
                        rejected["repost_or_boilerplate"] += 1
                        clean.append("")
                    else:
                        clean.append(sentence)
                        # Findings and conclusion text can supply a factual alternative.
                        if category != "body_reasoning" or corrective.search(sentence):
                            score = (category == "conclusion", bool(corrective.search(sentence)),
                                     len(claim_topics & _topic_words(sentence, stopwords)))
                            statements.setdefault(sentence, score)
                for index, sentence in enumerate(clean):
                    if not sentence:
                        continue
                    window = ""
                    for continuation in clean[index:index + settings["max_sentences"]]:
                        if not continuation:
                            break
                        window = f"{window} {continuation}".strip()
                        tokens = _tokens(window)
                        if len(tokens) > config["max_passage_words"]:
                            break
                        if len(tokens) < settings["min_words"]:
                            continue
                        topic_count = len(claim_topics & _topic_words(window, stopwords))
                        signal = bool(corrective.search(window))
                        # Allow short, explicit corrections in findings even when
                        # the article describes the subject via a pronoun.
                        if not topic_count and (category == "body_reasoning" or not signal):
                            continue
                        kind = "method_only" if method.search(window) and not signal else category
                        score = (topic_count, signal, len(tokens))
                        windows[kind].setdefault(window, score)
        if windows:
            ranked = [iter(sorted(windows[kind], key=windows[kind].get, reverse=True))
                      for kind in settings["categories"]]
            seen = set()
            retained = []
            while any(ranked) and len(retained) < settings["limit"]:
                for index, candidates in enumerate(ranked):
                    if candidates is None:
                        continue
                    for evidence in candidates:
                        if evidence not in seen:
                            seen.add(evidence)
                            retained.append({"text": evidence, "category": settings["categories"][index]})
                            break
                    else:
                        ranked[index] = None
                    if len(retained) >= settings["limit"]:
                        break
            return {"evidence_windows": retained,
                    "conclusion_candidates": sorted(statements, key=statements.get, reverse=True),
                    "extraction_counts": dict(rejected)}
    raise ArticleRejected("no_candidate_windows")
