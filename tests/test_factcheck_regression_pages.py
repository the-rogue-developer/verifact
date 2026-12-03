"""Re-extract saved real article pages and require the result logged at collection time.

The pages live in the ignored data tree (scripts/save_regression_pages.py),
because publisher text is not committed. Without them the test is skipped.
"""

import json
from pathlib import Path

import pytest

from verifact.config import load_config
from verifact.data.factcheck_articles import Article, ArticleRejected, extract_passage

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "processed" / "factchecks" / "regression-pages"
CASES = sorted(PAGES.glob("*/*.json")) if PAGES.is_dir() else []


@pytest.mark.skipif(not CASES, reason="no saved regression pages (see scripts/save_regression_pages.py)")
@pytest.mark.parametrize("case", CASES, ids=lambda path: f"{path.parent.name}/{path.stem[-12:]}")
def test_saved_pages_extract_exactly_as_logged(case):
    config = load_config(ROOT / "configs" / "factcheck_data.yaml")
    crawl = config["articles"]
    expected = json.loads(case.read_text(encoding="utf-8"))
    policy = crawl["publishers"][expected["publisher"]]
    html = case.with_suffix(".html").read_text(encoding="utf-8")
    try:
        result = extract_passage(Article(expected["url"], html, policy), expected["claim"], crawl,
                                 windows=config["independent_nli"]["windows"])
        error, windows = None, result["evidence_windows"]
    except ArticleRejected as exc:
        error, windows = str(exc), None
    assert error == expected["error"]
    assert windows == expected["windows"]
