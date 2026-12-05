"""Audit, split and report the fact-check continuation dataset."""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date, datetime, timezone
from itertools import islice
from pathlib import Path

from ..data.factcheck_articles import ArticleFetcher, ArticleRejected, extract_passage, publisher_domain, url_key
from ..data.factcheck_reasoning import contains_negation, corrected_title
from ..data.factchecks import api_key, discover, discover_all
from ..io import iter_jsonl, read_jsonl, write_jsonl
from ..labels import REFUTES, SUPPORTS
from ..preprocess.langid import detect_language
from .checkpoints import job_identity
from .factcheck_nli import (
    IndependentScorer,
    claim_only_baseline,
    copy_similarity_sweep,
    drop_near_copy_pairs,
    lexical_overlap_by_label,
    limit_negation,
    match_overlap,
    overlap_bin_edges,
    overlap_histogram,
    overlap_only_baseline,
    screen_reviews,
)
from .manifest import fingerprint_path, fingerprint_rows, write_metadata
from .training_data import check_overlap, claim_key, claim_keys

LABELS = (REFUTES, SUPPORTS)
SPLITS = ("train", "dev", "test_time", "test_publisher")
ARTICLE_URL_FIELDS = ("url", "evidence_url", "canonical_article_url")
XFACT_SPLITS = ("train", "dev", "test", "ood", "zeroshot")
REFERENCE_ROLES = {
    "fever_train", "fever_dev", "hindi_train", "hindi_dev", "hindi_test",
    *(f"xfact_{split}" for split in XFACT_SPLITS),
}


@dataclass
class References:
    claims: dict[str, set[str]]
    xfact_urls: set[str]
    xfact_domains: set[str]
    hashes: dict[str, str]

    def matches(self, row: dict) -> list[str]:
        keys = claim_keys(row)
        return [name for name, others in self.claims.items() if not keys.isdisjoint(others)]


def read_references(paths: dict) -> References:
    missing = REFERENCE_ROLES - paths.keys()
    if missing:
        raise ValueError(f"Missing overlap inputs: {', '.join(sorted(missing))}")
    references = References({}, set(), set(), {})
    csv.field_size_limit(sys.maxsize)
    for role, path in paths.items():
        references.hashes[role] = fingerprint_path(path)["sha256"]
        if role.startswith("xfact_"):
            with open(path, encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
                if not reader.fieldnames or "claim" not in reader.fieldnames:
                    raise ValueError(f"{role} requires a claim column")
                keys = set()
                # Read raw rows, including ambiguous ratings and rows with missing snippets.
                for row in reader:
                    keys.update(claim_keys(row))
                    if role in {"xfact_test", "xfact_ood"}:
                        site = publisher_domain(row.get("site") or "")
                        if site:
                            references.xfact_domains.add(site)
                        for field, value in row.items():
                            if isinstance(value, str) and (
                                field.startswith("link_") or field in {"url", "review_url", "reviewUrl"}
                            ) and (key := url_key(value)):
                                references.xfact_urls.add(key)
        else:
            keys = {key for row in iter_jsonl(path) for key in claim_keys(row)}
        if not keys:
            raise ValueError(f"{role} contains no claims to audit")
        references.claims[role] = keys
    return references


def rating_label(row: dict, config: dict) -> str:
    rating = claim_key(row["rating"])
    overrides = config["publisher_overrides"].get(row["publisher_domain"], {})
    label = overrides.get(rating, config["map"].get(rating))
    if label is None:
        raise ArticleRejected("unknown_rating")
    if label == "drop":
        raise ArticleRejected("dropped_rating")
    if label not in {*LABELS, "review_refutes"}:
        raise ValueError("Ratings must map to SUPPORTS, REFUTES, drop or review_refutes")
    if label == "review_refutes":
        approvals = {url_key(url) for url in config.get("approved_misleading_urls", [])}
        if url_key(row["url"]) not in approvals:
            raise ArticleRejected("misleading_needs_review")
        return REFUTES
    return label


def review_day(value: str) -> date:
    try:
        if len(value) == 10:
            return date.fromisoformat(value)
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if timestamp.tzinfo is not None:
            return timestamp.astimezone(timezone.utc).date()
    except ValueError:
        pass
    raise ArticleRejected("missing_or_invalid_review_date")


def compare_article(row: dict, urls: set[str]) -> bool:
    return any(url_key(row.get(field, "")) in urls for field in ARTICLE_URL_FIELDS)


def split_pairs(rows: list[dict], config: dict) -> tuple[dict[str, list[dict]], Counter]:
    dev_start = date.fromisoformat(str(config["dev_start"]))
    test_start = date.fromisoformat(str(config["test_start"]))
    holdout = {publisher_domain(name) for name in config["held_out_publishers"]} - {""}
    if dev_start >= test_start or not holdout:
        raise ValueError("Use ascending dev and test cutoffs and at least one held-out publisher")

    groups = {}
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, row in enumerate(rows):
        keys = {("claim", key) for key in claim_keys(row)}
        keys.update(("url", key) for name in ARTICLE_URL_FIELDS if (key := url_key(row.get(name, ""))))
        keys.add(("passage", claim_key(row["evidence"])))
        for key in keys:
            first = groups.setdefault(key, index)
            parents[root(index)] = root(first)

    candidates = defaultdict(list)
    drops = Counter()
    for index, row in enumerate(rows):
        day = review_day(row["review_date"])
        hosts = {row["publisher_domain"], publisher_domain(row["evidence_url"])}
        if hosts & holdout:
            if not config.get("chronological_proportions") and day < test_start:
                drops["older_held_out_publisher"] += 1
                continue
            split = "test_publisher"
        elif day >= test_start:
            split = "test_time"
        else:
            split = "dev" if day >= dev_start else "train"
        candidates[root(index)].append((split, day, row))

    splits = {name: [] for name in SPLITS}
    for group in candidates.values():
        split, _, chosen = max(group, key=lambda item: (SPLITS.index(item[0]), item[1], item[2]["id"]))
        if len({row["label"] for _, _, row in group}) > 1:
            drops["conflicting_duplicate_label"] += len(group)
            continue
        splits[split].append(chosen)
        drops["duplicate_or_cross_split_review"] += len(group) - 1
    for split in splits.values():
        split.sort(key=lambda row: (row["review_date"], row["id"]))
    check_overlap(splits["train"], {name: splits[name] for name in SPLITS[1:]})
    return splits, +drops


def label_counts(rows: list[dict]) -> dict:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def balance_train(rows: list[dict], refutes_share: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Cap REFUTES in mixed-label groups and expose single-label groups for review."""
    if not 0.5 <= refutes_share < 1:
        raise ValueError("REFUTES balancing share must be at least 0.5 and below 1")
    strata = defaultdict(list)
    for row in rows:
        strata[row["publisher_domain"], row["lang"]].append(row)
    rng = random.Random(seed)
    keep = set()
    matched = {row["contrast_group_id"] for row in rows if row.get("correction_source")}
    single_label_groups = []
    for (domain, lang), group in sorted(strata.items()):
        supports = [row for row in group if row["label"] == SUPPORTS]
        refutes = [row for row in group if row["label"] == REFUTES]
        if supports and refutes:
            cap = int(len(supports) * refutes_share / (1 - refutes_share) + 1e-9)
            paired = [row for row in refutes if row.get("contrast_group_id") in matched]
            unpaired = [row for row in refutes if row.get("contrast_group_id") not in matched]
            refutes = paired + rng.sample(unpaired, min(len(unpaired), max(0, cap - len(paired))))
        else:
            single_label_groups.append({"publisher": domain, "language": lang, "labels": label_counts(group)})
        keep.update(row["id"] for row in supports + refutes)
    return [row for row in rows if row["id"] in keep], single_label_groups


def _file(path: Path, rows: list[dict]) -> dict:
    write_jsonl(rows, path)
    return {"path": str(path), "rows": len(rows), "sha256": fingerprint_path(path)["sha256"]}


def _indicclaimbuster(config: dict, references: References, google: list[dict]) -> list[dict]:
    if not config["enabled"]:
        return []
    from ..data.tabular import load_pairs

    rows = load_pairs(config["path"], **config["columns"], source="indicclaimbuster")
    google_keys = {key for row in google for key in claim_keys(row)}
    return [row for row in rows if row["label"] in LABELS and not references.matches(row)
            and not (claim_keys(row) & google_keys)]


def _date_cutoffs(rows: list[dict], settings: dict) -> dict:
    proportions = settings.get("chronological_proportions")
    if not proportions:
        return settings
    if len(proportions) != 3 or any(part <= 0 for part in proportions) or abs(sum(proportions) - 1) > 1e-6:
        raise ValueError("The chronological split proportions must be three positive values adding to one")
    holdout = set(settings["held_out_publishers"])
    dates = sorted(review_day(row["review_date"]) for row in rows if row["publisher_domain"] not in holdout)
    boundaries = [i for i in range(1, len(dates)) if dates[i] != dates[i - 1]]
    if len(boundaries) < 2:
        return settings
    dev_at = min(boundaries[:-1], key=lambda i: abs(i / len(dates) - proportions[0]))
    test_at = min((i for i in boundaries if i > dev_at),
                  key=lambda i: abs(i / len(dates) - sum(proportions[:2])))
    return {**settings, "dev_start": dates[dev_at].isoformat(), "test_start": dates[test_at].isoformat()}


def _contrastive_pairs(splits: dict, references: References, config: dict) -> Counter:
    # Reserve original claims before screening corrections, including originals
    # in other splits. A correction always follows its original article split.
    occupied = {key for rows in splits.values() for row in rows for key in claim_keys(row)}
    sources = Counter()
    for rows in splits.values():
        derived = []
        for row in rows:
            candidates = row.pop("conclusion_candidates", [])
            audited = row.pop("nli_candidates", [])
            if row["label"] != REFUTES:
                continue
            if row.get("nli_screened"):
                choices = [(option["source"], option["claim"], option["corrected"]) for option in audited]
            else:
                titles = [("headline", row.get("article_title") or row.get("title", ""))]
                titles.extend(("conclusion", candidate) for candidate in candidates)
                choices = [(method, corrected_title(text, row["evidence"], row["claim"], config), None)
                           for method, text in titles]
            for method, text, scores in choices:
                if not text or claim_key(text) in occupied or references.matches({"claim": text}):
                    continue
                # Both arms use the exact same evidence, source and passage metadata.
                row["contrast_group_id"] = row["id"]
                if scores is not None:
                    row["nli_scores"] = {**row["nli_scores"], "corrected": scores}
                derived.append({**row, "id": row["id"] + "-correction", "claim": text,
                                "parent_claim": row["claim"], "label": SUPPORTS, "lang": detect_language(text),
                                "correction_source": method, "review_status": "pending_human_review"})
                occupied.add(claim_key(text))
                sources[method] += 1
                break
            else:
                sources["no_eligible_correction"] += 1
        rows.extend(derived)
    return sources


def _negation_by_label(rows: list[dict], markers: list[str], *, score_only: bool = False) -> dict:
    result = {}
    for label in LABELS:
        relevant = [row for row in rows if row["label"] == label]
        count = sum(row["unconstrained_negation"] if score_only and row.get("correction_source")
                    and "unconstrained_negation" in row else contains_negation(row["claim"], markers)
                    for row in relevant)
        result[label] = {"count": count, "total": len(relevant),
                         "share": count / len(relevant) if relevant else None}
    return result


def _negation_gap(shares: dict) -> float | None:
    values = [shares[label]["share"] for label in LABELS]
    return abs(values[0] - values[1]) if None not in values else None


def finalize_train(rows: list[dict], config: dict, negation_gap: float | None) -> tuple[list[dict], list, int]:
    """Cap negated SUPPORTS (when a gap is given), then balance labels.

    The cap runs first so that balancing sees the final SUPPORTS count; the
    other order leaves train far more REFUTES-heavy than refutes_share.
    Balancing samples REFUTES, which can move their negation share a little,
    so the gap is checked once more afterwards.
    """
    markers = config["title_support"]["negation"]
    share, seed = config["balance"]["refutes_share"], config["balance"]["seed"]
    removed = 0
    if negation_gap is not None:
        rows, removed = limit_negation(rows, markers, negation_gap, seed)
    rows, single_label = balance_train(rows, share, seed)
    if negation_gap is not None and (_negation_gap(_negation_by_label(rows, markers)) or 0) > negation_gap:
        rows, extra = limit_negation(rows, markers, negation_gap, seed)
        removed += extra
    return rows, single_label, removed


def finalize_train_matched(rows: list[dict], config: dict, negation_gap: float,
                           stopwords: set[str]) -> tuple[list[dict], list, int, dict]:
    """Cap negated SUPPORTS, then balance labels by overlap matching instead of random sampling.

    Matching and the negation cap each remove rows the other one measures:
    matching drops REFUTES (moving their negation share), the cap drops
    SUPPORTS (unbalancing some cells). So they alternate until both hold;
    every round only removes rows, so this settles within a few rounds. The
    last step is always a match, so the overlap distributions stay equal.
    """
    markers = config["title_support"]["negation"]
    share, seed = config["balance"]["refutes_share"], config["balance"]["seed"]
    rows, negated = limit_negation(rows, markers, negation_gap, seed)
    edges = overlap_bin_edges(rows, stopwords, config["balance"]["overlap_bins"])
    before = overlap_histogram(rows, stopwords, edges)
    removed = Counter()
    for rounds in range(1, 11):  # noqa: B007 - read after the loop: the number of rounds it took
        rows, info = match_overlap(rows, stopwords, edges, share, seed)
        removed.update(info["removed"])
        gap = _negation_gap(_negation_by_label(rows, markers)) or 0
        if gap <= negation_gap:
            break
        rows, extra = limit_negation(rows, markers, negation_gap, seed)
        negated += extra
    return rows, info["single_label_groups"], negated, {
        "bin_edges": edges, "rounds": rounds, "converged": gap <= negation_gap,
        "removed_by_matching": dict(removed), "before": before, "after": overlap_histogram(rows, stopwords, edges),
    }


def replay_reviews(directory: Path) -> tuple[list[dict], dict]:
    """Prefer the original discovery manifest. Older runs retained only their splits."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if report.get("profile") != "pilot":
        raise ValueError("Only a pilot report may be replayed")
    names = ("review_manifest",) if "review_manifest" in report["files"] else SPLITS
    rows = {}
    for name in names:
        path = directory / f"{name}.jsonl"
        if fingerprint_path(path)["sha256"] != report["files"][name]["sha256"]:
            raise ValueError(f"Saved pilot file changed since the report: {path}")
        for row in iter_jsonl(path):
            # New split files contain derived rows. Replay the publisher's review.
            if not row.get("correction_source"):
                rows.setdefault(row["id"], row)
    return list(rows.values()), {"previous_reviews": report["reviews_seen"], "recovered_reviews": len(rows),
                                 "original_manifest": names == ("review_manifest",)}


TRANSIENT_ERRORS = {"fetch_failed", "robots_unavailable", "publisher_paused_after_failures"}


class IncompleteCollection(RuntimeError):
    """Some articles failed for temporary reasons; the run can be resumed."""


def is_transient(error: str | None) -> bool:
    """Network trouble, rate limiting and server errors are retried later instead of being cached as drops."""
    if not error:
        return False
    if error in TRANSIENT_ERRORS:
        return True
    code = error.removeprefix("article_http_")
    return code.isdigit() and (code == "429" or int(code) >= 500)


def load_progress(path: Path, identity: str) -> dict:
    """Per-review results from earlier runs with the same extraction settings; a torn last line is ignored."""
    done = {}
    if not path.is_file():
        return done
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("identity") == identity:
                done[entry["id"]] = entry
    if done:
        print(f"Resuming: {len(done)} article results restored from {path}", file=sys.stderr, flush=True)
    return done


def prepare_retry(path: Path, identity: str, retry: dict, publisher_of: dict) -> dict:
    """Drop saved results selected for a re-fetch and re-stamp the rest for the current extractor.

    Used after an extractor fix that targets one publisher: only the selected
    failures are fetched again, everything else is kept. Re-stamping asserts
    the fix leaves other output unchanged, which the regression check verifies.
    Each retried entry records its round, so a page is retried at most
    `max_rounds` times (e.g. an HTTP 403 stays dropped after one retry).
    """
    if not path.is_file():
        return {"retried": {}, "kept": 0}
    entries = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    older = {entry.get("identity") for entry in entries} - {identity}
    if len(older) > 1:
        raise ValueError("The progress log mixes several older extraction settings; refusing to re-stamp it")
    reasons, publishers = set(retry["reasons"]), set(retry["publishers"])
    retried, kept, rounds = Counter(), [], {}
    for entry in entries:
        error = entry["outcome"][1]
        if (publisher_of.get(entry["id"]) in publishers and error in reasons
                and entry.get("retry_round", 0) < retry.get("max_rounds", 1)):
            retried[error] += 1
            rounds[entry["id"]] = entry.get("retry_round", 0) + 1
        else:
            kept.append({**entry, "identity": identity})
    backup = path.with_name(f"{path.name}.before-retry-{datetime.now():%Y%m%d-%H%M%S}")
    path.replace(backup)
    with open(path, "w", encoding="utf-8") as handle:
        for entry in kept:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Retry: re-fetching {sum(retried.values())} saved failures {dict(retried)}; kept {len(kept)} results "
          f"(backup: {backup.name})", file=sys.stderr, flush=True)
    return {"retried": dict(retried), "kept": len(kept), "rounds": rounds, "backup": str(backup)}


def _review_manifest(rows, publishers):
    fields = ("id", "claim", "orig_claim", "lang", "review_language", "title", "rating", "publisher",
              "publisher_domain", "url", "review_date", "source", "discovery_lane")
    for row in rows:
        policy = publishers.get(row["publisher_domain"])
        if policy and not policy.get("disabled_reason"):
            yield {name: row[name] for name in fields if name in row}


def collect_dataset(config: dict, output: Path, limit: int, *, sources=None, fetcher=None,
                    reviewed_hinglish: Path | None = None, profile: str = "pilot",
                    replay: dict | None = None, prepare_candidates: bool = False, nli_scorer=None,
                    retry: dict | None = None) -> dict:
    key = api_key() if sources is None else os.environ.get("FACTCHECK_API_KEY", "").strip()
    if limit < 1:
        raise ValueError("The review limit must be positive")
    references = read_references(config["references"])
    lang_reviews = {}
    if reviewed_hinglish:
        lang_reviews = {row["id"]: row["lang"] for row in read_jsonl(reviewed_hinglish)}
        if not set(lang_reviews.values()) <= {"en", "hi", "hi-Latn", "other"}:
            raise ValueError("Hinglish reviews need lang en, hi, hi-Latn or other")
    crawl = config["articles"]
    nli_config = config.get("independent_nli", {})
    use_nli = nli_config.get("enabled", False)
    if prepare_candidates and not use_nli:
        raise ValueError("Candidate preparation requires independent NLI to be enabled")
    publishers = crawl["publishers"]
    collection = config["collection"]
    pilot = profile == "pilot"
    if sources is not None:
        source = sources
    elif pilot:
        source = discover(collection, limit, pilot=pilot, publishers=publishers)
    else:
        source = discover_all(collection, publishers)
    reviews = list(islice(source, limit))
    if key and any(key in value for row in reviews for value in row.values() if isinstance(value, str)):
        raise ValueError("A source field contains the API credential")
    files = {}
    # The manifest is the restart point: a resumed run reads it instead of querying Google again.
    files["review_manifest"] = _file(output / "review_manifest.jsonl", list(_review_manifest(reviews, publishers)))

    accepted = []
    drops, xfact_domains, rating_seen, overlap_counts = Counter(), Counter(), Counter(), Counter()
    drops_by_publisher = defaultdict(Counter)
    extraction_by_publisher = defaultdict(Counter)
    usable_sections = defaultdict(Counter)
    filtered_candidates = defaultdict(Counter)
    yields = {name: defaultdict(Counter) for name in ("publisher", "language")}
    labels_by_group = {name: defaultdict(Counter) for name in ("publisher", "language")}
    configured_publishers = {}
    jobs = defaultdict(list)
    for host, policy in publishers.items():
        publisher = policy.get("publisher_domain", host)
        configured_publishers[publisher] = policy.get("disabled_reason") or "enabled"
        yields["publisher"][publisher].update({"seen": 0, "usable": 0, "retained": 0})

    for n, found in enumerate(reviews):
        row = {**found, "lang": lang_reviews.get(found["id"], found["lang"])}
        policy = publishers.get(row["publisher_domain"])
        publisher = (policy or {}).get("publisher_domain", row["publisher_domain"]) or "(unknown)"
        row["publisher_domain"] = publisher
        for group, name in (("publisher", publisher), ("language", row["lang"])):
            yields[group][name].update({"seen": 1, "usable": 0, "retained": 0})
        try:
            if not row["claim"] or not row["url"]:
                raise ArticleRejected("missing_claim_or_url")
            if not policy or policy.get("disabled_reason"):
                raise ArticleRejected((policy or {}).get("disabled_reason") or "publisher_not_approved")
            if policy.get("pilot_only") and not pilot:
                raise ArticleRejected("pilot_only_publisher")
            if row["lang"] == "other" or row["review_language"].split("-")[0].casefold() not in {"", "hi", "en"}:
                raise ArticleRejected("language_out_of_scope")
            review_day(row["review_date"])
            rating_seen[row["rating"]] += 1
            matches = references.matches(row)
            overlap_counts.update(matches)
            same_domain = any(site == publisher or site.endswith("." + publisher)
                              or publisher.endswith("." + site) for site in references.xfact_domains)
            if same_domain:
                xfact_domains[publisher] += 1
            if compare_article(row, references.xfact_urls):
                raise ArticleRejected("xfact_article_overlap")
            if matches:
                raise ArticleRejected("reference_claim_overlap")
            if same_domain and collection["exclude_xfact_publisher_domains"]:
                raise ArticleRejected("xfact_publisher_overlap")
            row["label"] = rating_label(row, config["ratings"])
            jobs[publisher].append((n, row))
        except ArticleRejected as exc:
            drops[str(exc)] += 1
            drops_by_publisher[publisher][str(exc)] += 1

    def fetch_review(client, row, publisher):
        """Return (pair, error, failed_during_extraction) for one review article."""
        extraction = False
        try:
            article = client.fetch(row["url"], references.xfact_urls)
            final_domain = publisher_domain(article.url)
            if article.policy.get("publisher_domain", final_domain) != publisher:
                raise ArticleRejected("publisher_changed_on_redirect")
            extraction = True
            passage = extract_passage(article, row["claim"], crawl,
                                      windows=nli_config["windows"] if use_nli else None)
            extraction = False
            if compare_article(passage, references.xfact_urls):
                raise ArticleRejected("xfact_article_overlap")
            if canonical := passage.get("canonical_article_url"):
                domain = publisher_domain(canonical)
                if (publishers.get(domain) or {}).get("publisher_domain", domain) != publisher:
                    raise ArticleRejected("article_canonical_publisher_mismatch")
            if key and key in json.dumps(passage, ensure_ascii=False):
                raise ArticleRejected("unexpected_credential_in_source")
            return ({**row, **passage, "evidence_url": article.url,
                     "publisher_policy_url": article.policy["policy_url"]}, None, False)
        except ArticleRejected as exc:
            return None, str(exc), extraction

    progress_path = output / "article_progress.jsonl"
    use_cache = use_nli
    # Per-review results survive interruption. The key leaves out politeness
    # settings (delays, timeouts), which do not change what is extracted.
    extraction_identity = job_identity({
        "articles": {name: value for name, value in crawl.items()
                     if name not in {"delay_seconds", "timeout_seconds", "user_agent"}},
        "windows": nli_config.get("windows"), "languages": lang_reviews, "references": references.hashes,
        "exclude_xfact_publisher_domains": collection["exclude_xfact_publisher_domains"],
        "ratings": config["ratings"],
        "extractors": [fingerprint_path(Path(__file__).parents[1] / "data" / name)["sha256"]
                       for name in ("factcheck_articles.py", "factcheck_reasoning.py")]})
    retry_info = {}
    if retry and use_cache:
        publisher_of = {row["id"]: publisher for publisher, items in jobs.items() for _, row in items}
        retry_info = prepare_retry(progress_path, extraction_identity, retry, publisher_of)
    done = load_progress(progress_path, extraction_identity) if use_cache else {}
    progress_lock = threading.Lock()
    transient = Counter()
    stop = threading.Event()

    def process_publisher(job):
        publisher, items = job
        # Schedule each publisher on a single worker to keep per-site crawl limits.
        client = fetcher if fetcher is not None else ArticleFetcher(crawl, pilot=pilot)
        backoff = collection.get("retry_backoff_seconds", [30, 120])
        outcomes, fetched, failures_in_a_row, started = [], 0, 0, time.monotonic()
        pending = sum(row["id"] not in done for _, row in items)
        for position, row in items:
            if stop.is_set():
                break
            saved = done.get(row["id"])
            if saved and saved["row"] == fingerprint_rows([row]):
                outcomes.append((position, row, *saved["outcome"]))
                continue
            if failures_in_a_row >= collection.get("max_consecutive_transient_failures", 20):
                outcomes.append((position, row, None, "publisher_paused_after_failures", False))
                transient[publisher] += 1
                continue
            for attempt in range(collection.get("max_transient_retries", 2) + 1):
                pair, error, extraction = fetch_review(client, row, publisher)
                if not is_transient(error) or attempt == collection.get("max_transient_retries", 2):
                    break
                # Back off before retrying, and forget a robots.txt that failed to load.
                time.sleep(backoff[min(attempt, len(backoff) - 1)])
                robots = getattr(client, "robots", {})
                for origin in [origin for origin, rules in robots.items() if rules is None]:
                    del robots[origin]
            fetched += 1
            outcomes.append((position, row, pair, error, extraction))
            if is_transient(error):
                transient[publisher] += 1
                failures_in_a_row += 1
                if failures_in_a_row == collection.get("max_consecutive_transient_failures", 20):
                    print(f"{publisher}: {failures_in_a_row} failures in a row; pausing this publisher. "
                          "Rerun later to resume.", file=sys.stderr, flush=True)
            else:
                failures_in_a_row = 0
                if use_cache:
                    entry = {"identity": extraction_identity, "id": row["id"], "row": fingerprint_rows([row]),
                             "outcome": [pair, error, extraction]}
                    if row["id"] in retry_info.get("rounds", {}):
                        entry["retry_round"] = retry_info["rounds"][row["id"]]
                    with progress_lock, open(progress_path, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if fetched % collection["progress_every"] == 0:
                rate = (time.monotonic() - started) / fetched
                print(f"{publisher}: fetched {fetched}/{pending} new articles "
                      f"({len(items) - pending} restored), ~{rate * (pending - fetched) / 60:.0f} min left",
                      file=sys.stderr, flush=True)
        return outcomes

    cache_path = output / "article_candidates.jsonl"
    cache_manifest = output / "article_candidates_manifest.json"
    identity = job_identity({"reviews": fingerprint_rows(reviews), "articles": crawl,
                             "windows": nli_config.get("windows"),
                             "languages": lang_reviews, "references": references.hashes,
                             "exclude_xfact_publisher_domains": collection["exclude_xfact_publisher_domains"],
                             "ratings": config["ratings"],
                             "extractors": [fingerprint_path(Path(__file__).parents[1] / "data" / name)["sha256"]
                                            for name in ("factcheck_articles.py", "factcheck_reasoning.py")]})
    cached = json.loads(cache_manifest.read_text(encoding="utf-8")) if use_cache and cache_manifest.is_file() else None
    if (cached and not retry_info and cache_path.is_file() and cached["identity"] == identity
            and cached["sha256"] == fingerprint_path(cache_path)["sha256"]):
        resolved = [entry["outcome"] for entry in iter_jsonl(cache_path)]
        print(f"Restored {len(resolved)} cached article outcomes", file=sys.stderr, flush=True)
    else:
        workers = collection["pilot_workers" if pilot else "full_workers"] if fetcher is None else 1
        pool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs))))
        futures = [pool.submit(process_publisher, job) for job in jobs.items()]
        try:
            # Poll so that Ctrl+C reaches the main thread on Windows too.
            while wait(futures, timeout=1).not_done:
                pass
            resolved = [item for future in futures for item in future.result()]
        except KeyboardInterrupt:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            raise IncompleteCollection("Interrupted; finished articles are saved. Rerun the same command to resume.")                 from None
        pool.shutdown()
        if transient:
            # Do not build a dataset with holes: transient failures are retried on the next run.
            raise IncompleteCollection(f"{sum(transient.values())} articles failed transiently "
                                       f"({dict(transient)}); rerun the same command to resume.")
        if use_cache:
            file = _file(cache_path, [{"outcome": item} for item in resolved])
            write_metadata(cache_manifest, {**file, "identity": identity})
    if prepare_candidates:
        return {"profile": profile, "reviews_seen": len(reviews), "article_outcomes": len(resolved),
                "reviews_with_windows": sum(item[2] is not None for item in resolved),
                "candidate_cache": str(cache_path),
                "retry": {key: value for key, value in retry_info.items() if key != "rounds"} or None}
    screened = {}
    nli_audit = []
    nli_by_id = {}
    if use_nli:
        scorer = nli_scorer if nli_scorer is not None else IndependentScorer(
            nli_config, output / "independent_nli_scores.sqlite"
        )
        verified, nli_audit, _ = screen_reviews(
            [item[2] for item in resolved if item[2] is not None], config, scorer,
            lambda text: bool(references.matches({"claim": text})),
        )
        screened = {row["id"]: row for row in verified}
        nli_by_id = {entry["id"]: entry for entry in nli_audit}
        files["nli_audit"] = _file(output / "nli_audit.jsonl", nli_audit)
    for _, row, pair, error, extraction in sorted(resolved, key=lambda item: item[0]):
        publisher = row["publisher_domain"]
        if use_nli and pair is not None:
            pair = screened.get(pair["id"])
            if pair is None:
                error = nli_by_id[row["id"]]["outcome"]
        if error:
            drops[error] += 1
            drops_by_publisher[publisher][error] += 1
            if extraction:
                extraction_by_publisher[publisher][error] += 1
            continue
        accepted.append(pair)
        usable_sections[publisher][pair["evidence_section"]] += 1
        filtered_candidates[publisher].update(pair["extraction_counts"])
        for group, name in (("publisher", publisher), ("language", row["lang"])):
            yields[group][name]["usable"] += 1
            labels_by_group[group][name][row["label"]] += 1

    split_settings = _date_cutoffs(accepted, config["split"])
    splits, split_drops = split_pairs(accepted, split_settings)
    n_original_by_split = {name: len(rows) for name, rows in splits.items()}
    true_reviews = sum(row["label"] == SUPPORTS for rows in splits.values() for row in rows)
    corrections = _contrastive_pairs(splits, references, config["title_support"])
    for name in SPLITS:
        splits[name], copies = drop_near_copy_pairs(splits[name], config["title_support"]["near_copy_similarity"])
        if copies:
            split_drops[f"near_copy_pair_{name}"] = copies
    before = label_counts(splits["train"])
    markers = config["title_support"]["negation"]
    negation_stages = {"before_preference": _negation_by_label(splits["train"], markers, score_only=True),
                       "after_preference": _negation_by_label(splits["train"], markers)}
    stopwords = set(crawl["reasoning"]["topic_stopwords"])
    overlap_matching = unmatched_train = None
    if use_nli and config["balance"].get("overlap_bins"):
        # The plain balanced train is kept only to measure the baselines before matching.
        unmatched_train, _, _ = finalize_train(splits["train"], config, nli_config["train_negation_gap"])
        splits["train"], single_label, removed_supports, overlap_matching = finalize_train_matched(
            splits["train"], config, nli_config["train_negation_gap"], stopwords)
    else:
        splits["train"], single_label, removed_supports = finalize_train(
            splits["train"], config, nli_config["train_negation_gap"] if use_nli else None)
    if use_nli:
        split_drops["balancing_removed_negated_supports"] = removed_supports
    negation_stages["after_downsampling"] = _negation_by_label(splits["train"], markers)
    after = label_counts(splits["train"])
    if removed := before[REFUTES] - after[REFUTES]:
        split_drops["balancing_removed_refutes"] = removed
    for index, name in enumerate(SPLITS):
        check_overlap(splits[name], {held: splits[held] for held in SPLITS[index + 1:]})

    rows = [row for split in splits.values() for row in split]
    originals = [row for row in rows if not row.get("correction_source")]
    examples = {}
    rng = random.Random(config["balance"]["seed"])
    for label in LABELS:
        pool = [row for row in rows if row["label"] == label]
        hindi = [row for row in pool if row["lang"] == "hi"]
        count = min(collection["review_examples"], len(pool))
        sample = rng.sample(hindi, min(collection["min_hindi_examples"], len(hindi), count))
        selected = {row["id"] for row in sample}
        sample += rng.sample([row for row in pool if row["id"] not in selected], count - len(sample))
        rng.shuffle(sample)
        examples[label] = sample
        fields = ("claim", "evidence", "label", "url", "lang", "evidence_section", "contrast_group_id",
                  "parent_claim", "correction_source", "review_status", "nli_scores")
        key_name = f"{label.lower()}_examples"
        files[key_name] = _file(output / f"{key_name}.jsonl", [
            {field: row[field] for field in fields if field in row} for row in sample
        ])

    hinglish = [row for row in originals if row["lang"] == "hi-Latn"]
    confirmed = [row for row in hinglish if lang_reviews.get(row["id"]) == "hi-Latn"]
    for row in originals:
        for group, value in (("publisher", row["publisher_domain"]), ("language", row["lang"])):
            yields[group][value]["retained"] += 1
    files.update({name: _file(output / f"{name}.jsonl", data) for name, data in splits.items()})
    files["hinglish_to_review"] = _file(output / "hinglish_to_review.jsonl", [
        {name: row[name] for name in ("id", "claim", "lang", "url")} for row in hinglish
        if row["id"] not in lang_reviews
    ])
    if config["indicclaimbuster"]["enabled"]:
        supplementary = _indicclaimbuster(config["indicclaimbuster"], references, accepted)
        files["indicclaimbuster"] = _file(output / "indicclaimbuster.jsonl", supplementary)
    categories = Counter(row["evidence_section"] for row in accepted)
    report = {
        "profile": profile, "review_limit": limit, "reviews_seen": len(reviews), "usable_pairs": len(accepted),
        "replay": replay, "yield": yields, "usable_label_counts": label_counts(accepted),
        "usable_labels_by_group": labels_by_group,
        "train_labels_before_balancing": before, "train_labels_after_balancing": after,
        "train_single_label_groups": single_label,
        "split_labels": {name: label_counts(data) for name, data in splits.items()},
        "split_originals_before_balancing": n_original_by_split, "split_rows": {name: len(data) for name, data in splits.items()},
        "split_cutoffs": {name: split_settings[name] for name in ("dev_start", "test_start", "held_out_publishers")},
        "collection_drops": drops, "split_and_balance_drops": split_drops,
        "publishers": configured_publishers, "drops_by_publisher": drops_by_publisher,
        "extraction_failures_by_publisher": extraction_by_publisher, "passage_categories": categories,
        "evidence_sections_by_publisher": usable_sections, "filtered_candidates_by_publisher": filtered_candidates,
        "ratings_seen": rating_seen, "reference_claim_matches": overlap_counts,
        "xfact_test_ood_publisher_matches": xfact_domains,
        "hinglish_candidates": len(hinglish), "hinglish_confirmed": len(confirmed) if reviewed_hinglish else None,
        "hinglish_pending_review": len(hinglish) - len(confirmed),
        "references_sha256": references.hashes,
        "contrastive_supports": {"derived": sum(bool(row.get("correction_source")) for row in rows),
                                 "pending_human_review": sum(bool(row.get("correction_source")) for row in rows),
                                 "true_rated": true_reviews, "by_source": corrections},
        "negation_by_label": _negation_by_label(rows, markers),
        "train_negation_by_label": _negation_by_label(splits["train"], markers),
        "hindi_review_examples": {label: sum(row["lang"] == "hi" for row in sample)
                                  for label, sample in examples.items()},
        "files": files,
    }
    if use_nli:
        report["independent_nli"] = {
            key: nli_config[key] for key in ("model", "revision", "precision", "contradiction_threshold",
                                             "entailment_threshold", "near_copy_similarity", "max_length")
        }
        report["nli_review_outcomes"] = Counter(entry["outcome"] for entry in nli_audit)
        # Statement-level rules remove a proposed correction outright; the
        # window-level checks below count (passage, correction) combinations.
        report["nli_correction_rejections"] = {
            "statement_rules": sum((Counter(entry.get("rejected_corrections", {})) for entry in nli_audit), Counter()),
            "window_checks": {name: sum(entry.get(f"{name}_corrections", 0) for entry in nli_audit)
                              for name in ("near_copy", "off_topic", "unsupported", "overlength")},
            "reviews_losing_their_correction": sum(
                entry["outcome"].startswith("refutes_only_") for entry in nli_audit),
        }
        report["correction_near_copy_sweep"] = copy_similarity_sweep(
            [row for split in splits.values() for row in split], [0.84, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5])
        report["train_negation_stages"] = negation_stages
        report["train_negation_gap_by_stage"] = {stage: _negation_gap(shares)
                                                 for stage, shares in negation_stages.items()}
        report["train_negation_gap"] = _negation_gap(negation_stages["after_downsampling"])
        report["claim_only_baseline"] = claim_only_baseline(splits, config["claim_only_baseline"])
        report["train_lexical_overlap_by_label"] = lexical_overlap_by_label(splits["train"], stopwords)
        tests = {name: splits[name] for name in ("test_time", "test_publisher")}
        report["overlap_only_baseline"] = overlap_only_baseline(splits["train"], tests, stopwords)
        if overlap_matching is not None:
            report["train_overlap_matching"] = overlap_matching
            unmatched = {**splits, "train": unmatched_train}
            report["before_overlap_matching"] = {
                "train_labels": label_counts(unmatched_train),
                "train_negation_gap": _negation_gap(_negation_by_label(unmatched_train, markers)),
                "train_lexical_overlap_by_label": lexical_overlap_by_label(unmatched_train, stopwords),
                "claim_only_baseline": claim_only_baseline(unmatched, config["claim_only_baseline"]),
                "overlap_only_baseline": overlap_only_baseline(unmatched_train, tests, stopwords),
            }
    if pilot:
        targets = collection["targets"]
        metrics = {"usable_share": (len(accepted) / max(1, len(reviews)), targets["usable_share"]),
                   "hindi_pairs": (sum(row["lang"] == "hi" for row in accepted), 1),
                   "publishers": (sum(counts["usable"] > 0 for counts in yields["publisher"].values()),
                                  targets["publishers"]),
                   "train_supports_share": (after[SUPPORTS] / max(1, sum(after.values())),
                                            targets["train_supports_share"])}
        report["pilot_targets"] = {name: {"actual": actual, "target": target, "passes": actual >= target}
                                   for name, (actual, target) in metrics.items()}
        report["pilot_targets"]["reasoning_examples_reviewed"] = {"passes": None}
    write_metadata(output / "report.json", report)
    return report
