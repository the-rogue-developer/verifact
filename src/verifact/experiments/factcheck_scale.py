"""Count the reviews the Fact Check API offers and project dataset sizes from pilot rates.

This reads only ClaimReview metadata (no article downloads). The projection
multiplies each publisher's available reviews by the share of its pilot
reviews that survived every filter, then spreads the survivors over the
splits in the same proportions as the pilot.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ..data.factcheck_articles import ArticleRejected
from ..data.factchecks import claim_pages, review_records

LANGUAGES = ("en", "hi")
NON_HOLDOUT_SPLITS = ("train", "dev", "test_time")


def enabled_hosts(publishers: dict) -> list[str]:
    return [host for host, policy in publishers.items() if not policy.get("disabled_reason")]


def count_available(config: dict, *, page_cap: int, pages=claim_pages) -> dict:
    """Page through every enabled publisher × language with no query and count unique reviews."""
    from .factcheck_data import rating_label

    publishers = config["articles"]["publishers"]
    api = config["collection"]
    strata, seen = {}, set()
    by_publisher = defaultdict(Counter)
    for host in enabled_hosts(publishers):
        publisher = publishers[host].get("publisher_domain", host)
        for language in LANGUAGES:
            stream = pages("", language, publisher=host, max_pages=page_cap, page_size=100,
                           timeout_seconds=api["timeout_seconds"], delay_seconds=api["delay_seconds"])
            counted = {"pages": 0, "reviews": 0, "new_unique": 0, "labels": Counter(), "first": None, "last": None}

            def counting(stream=stream, counted=counted):
                for page in stream:
                    counted["pages"] += 1
                    yield page

            for row in review_records(counting(), language):
                counted["reviews"] += 1
                # Reviews from other sites can appear under a publisher filter; keep the requested one.
                if row["publisher_domain"] != publisher and not row["publisher_domain"].endswith("." + publisher):
                    counted["labels"]["other_publisher"] += 1
                    continue
                try:
                    label = rating_label(row, config["ratings"])
                except ArticleRejected as exc:
                    label = str(exc)
                counted["labels"][label] += 1
                day = row["review_date"][:10]
                if day:
                    counted["first"] = min(filter(None, [counted["first"], day]))
                    counted["last"] = max(filter(None, [counted["last"], day]))
                if row["id"] not in seen:
                    seen.add(row["id"])
                    counted["new_unique"] += 1
                    by_publisher[publisher]["unique"] += 1
                    by_publisher[publisher][label] += 1
            counted["may_be_truncated"] = counted["pages"] >= page_cap
            strata[f"{host}|{language}"] = counted
    return {"page_cap": page_cap, "strata": strata, "by_publisher": {name: dict(counts)
                                                                     for name, counts in by_publisher.items()},
            "unique_reviews": len(seen)}


def project_sizes(available: dict, pilot: dict, config: dict, *, include_pilot_only: bool) -> dict:
    """Scale pilot survival rates up to the available review counts."""
    publishers = config["articles"]["publishers"]
    holdout = set(config["split"]["held_out_publishers"])
    pilot_yield = pilot["yield"]["publisher"]
    seen_total = sum(row["seen"] for name, row in pilot_yield.items() if name not in holdout)
    usable_total = sum(row["usable"] for name, row in pilot_yield.items() if name not in holdout)
    fallback = usable_total / seen_total if seen_total else 0.0

    usable = {"holdout": 0.0, "other": 0.0}
    rates = {}
    for name, counts in available["by_publisher"].items():
        policy = publishers.get(name, {})
        if policy.get("pilot_only") and not include_pilot_only:
            rates[name] = {"available": counts["unique"], "excluded": "pilot_only"}
            continue
        row = pilot_yield.get(name, {})
        rate, source = ((row["usable"] / row["seen"], "pilot") if row.get("seen")
                        else (fallback, "pooled_pilot_rate_no_pilot_reviews"))
        rates[name] = {"available": counts["unique"], "survival_rate": rate, "rate_source": source,
                       "expected_usable_reviews": counts["unique"] * rate}
        usable["holdout" if name in holdout else "other"] += counts["unique"] * rate

    # Rows per usable review (SUPPORTS corrections add rows, balancing removes some), from the pilot.
    rows = pilot["split_rows"]
    pilot_other = sum(row["usable"] for name, row in pilot_yield.items() if name not in holdout)
    pilot_holdout = sum(row["usable"] for name, row in pilot_yield.items() if name in holdout)
    sizes = {name: round(usable["other"] * rows[name] / pilot_other) if pilot_other else None
             for name in NON_HOLDOUT_SPLITS}
    sizes["test_publisher"] = round(usable["holdout"] * rows["test_publisher"] / pilot_holdout) if pilot_holdout else None
    labels = {name: {label: round(sizes[name] * count / max(1, sum(pilot["split_labels"][name].values())))
                     for label, count in pilot["split_labels"][name].items()} if sizes[name] is not None else None
              for name in sizes}
    return {"include_pilot_only": include_pilot_only, "publishers": rates,
            "expected_usable_reviews": {key: round(value) for key, value in usable.items()},
            "split_rows": sizes, "split_labels": labels}
