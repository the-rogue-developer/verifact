from pathlib import Path

from verifact.config import load_config
from verifact.experiments.factcheck_scale import count_available, enabled_hosts, project_sizes

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "factcheck_data.yaml"


def _claim(text, site, rating="False", language="en"):
    return {"text": text, "claimReview": [{
        "publisher": {"name": site, "site": site}, "url": f"https://{site}/{abs(hash(text))}",
        "languageCode": language, "textualRating": rating, "reviewDate": "2025-05-01T00:00:00Z"}]}


def test_count_pages_dedupes_and_maps_ratings_without_network(monkeypatch):
    monkeypatch.setenv("FACTCHECK_API_KEY", "test-only-credential")
    config = load_config(CONFIG)
    calls = []

    def pages(query, language, *, publisher, max_pages, page_size, **_):
        calls.append((publisher, language, query))
        if publisher == "altnews.in" and language == "en":
            yield [_claim("A viral video shows a flood", "altnews.in"),
                   _claim("The photo is genuine", "altnews.in", rating="True")]
            yield [_claim("A viral video shows a flood", "altnews.in"),  # repeated across pages
                   _claim("Unrelated", "example.org")]
        elif publisher == "factly.in" and language == "en":
            yield [_claim("A minister said the scheme closed", "factly.in", rating="Mostly True")]

    result = count_available(config, page_cap=5, pages=pages)
    hosts = enabled_hosts(config["articles"]["publishers"])
    assert "boomlive.in" not in hosts and len(calls) == 2 * len(hosts)
    assert all(query == "" for _, _, query in calls)
    assert result["unique_reviews"] == 3
    assert result["by_publisher"]["altnews.in"] == {"unique": 2, "REFUTES": 1, "SUPPORTS": 1}
    assert result["by_publisher"]["factly.in"] == {"unique": 1, "dropped_rating": 1}
    assert result["strata"]["altnews.in|en"]["labels"]["other_publisher"] == 1


def test_projection_scales_pilot_rates_and_excludes_pilot_only_publishers():
    config = load_config(CONFIG)
    available = {"by_publisher": {"altnews.in": {"unique": 1000}, "factly.in": {"unique": 200},
                                  "vishvasnews.com": {"unique": 500}, "newschecker.in": {"unique": 100}}}
    pilot = {"yield": {"publisher": {"altnews.in": {"seen": 100, "usable": 50},
                                     "factly.in": {"seen": 10, "usable": 5},
                                     "vishvasnews.com": {"seen": 100, "usable": 25},
                                     "newschecker.in": {"seen": 0, "usable": 0}}},
             "split_rows": {"train": 60, "dev": 10, "test_time": 20, "test_publisher": 6},
             "split_labels": {"train": {"REFUTES": 36, "SUPPORTS": 24}, "dev": {"REFUTES": 10},
                              "test_time": {"REFUTES": 20}, "test_publisher": {"REFUTES": 6}}}
    config["articles"]["publishers"]["vishvasnews.com"]["pilot_only"] = True  # as in the pilot configuration
    config["split"]["held_out_publishers"] = ["factly.in"]
    full = project_sizes(available, pilot, config, include_pilot_only=False)
    assert full["publishers"]["vishvasnews.com"]["excluded"] == "pilot_only"
    # newschecker had no pilot reviews and borrows the pooled non-holdout rate 75/200.
    assert full["publishers"]["newschecker.in"]["rate_source"] == "pooled_pilot_rate_no_pilot_reviews"
    assert full["expected_usable_reviews"] == {"holdout": 100, "other": 538}
    # Pilot: 75 usable non-holdout reviews became 60 train rows.
    assert full["split_rows"]["train"] == round(537.5 * 60 / 75)
    assert full["split_labels"]["train"]["SUPPORTS"] == round(full["split_rows"]["train"] * 24 / 60)
    assert full["split_rows"]["test_publisher"] == round(100 * 6 / 5)
