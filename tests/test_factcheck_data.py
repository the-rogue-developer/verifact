import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from verifact.config import load_config
from verifact.data import factchecks
from verifact.data.factcheck_articles import Article, ArticleFetcher, ArticleRejected, extract_passage, url_key
from verifact.data.factcheck_reasoning import contains_negation, corrected_title
from verifact.experiments.factcheck_data import (
    REFERENCE_ROLES,
    _contrastive_pairs,
    _date_cutoffs,
    balance_train,
    collect_dataset,
    rating_label,
    read_references,
    replay_reviews,
    split_pairs,
)
from verifact.io import write_jsonl
from verifact.labels import REFUTES, SUPPORTS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "factcheck_data.yaml"
PASSAGE = ("According to the district office, registration takes place at the district offices throughout the year. The application records "
           "list the issue date and original recipient along with the number of dependants.")


def config():
    result = load_config(CONFIG)
    result["articles"]["delay_seconds"] = 0
    result["independent_nli"]["enabled"] = False
    return result


def review(name, *, label=REFUTES, host="altnews.in", day="2024-01-01", lang="en", **overrides):
    url = f"https://{host}/{name}"
    return {"id": name, "claim": f"Claim {name}", "orig_claim": "", "lang": lang,
            "rating": "correct" if label == SUPPORTS else "fake", "publisher": host,
            "publisher_domain": host, "url": url, "evidence_url": url, "evidence": f"Evidence for {name}",
            "review_date": day, "review_language": "hi" if lang.startswith("hi") else lang,
            "source": "google-factcheck", "label": label, **overrides}


def reference_fixture(tmp_path):
    paths = {}
    for role in REFERENCE_ROLES:
        if role.startswith("xfact_"):
            path = tmp_path / f"{role}.tsv"
            path.write_text("site\tclaim\torig_claim\tlink_1\tlabel\n"
                            f"www.altnews.in\t{role} claim\toriginal {role}\t"
                            "http://www.altnews.in/shared/?utm_campaign=abc\tpartly true/misleading\n",
                            encoding="utf-8")
        else:
            path = tmp_path / f"{role}.jsonl"
            write_jsonl([{"claim": f"{role} claim", "orig_claim": f"original {role}"}], path)
        paths[role] = str(path)
    return paths


def test_google_pagination_and_secret_redaction(monkeypatch):
    key = "test-only-credential"
    monkeypatch.setenv("FACTCHECK_API_KEY", key)
    requests = []

    class Opener:
        def open(self, request, *, timeout):
            requests.append(request)
            return io.BytesIO(json.dumps({"claims": [{"text": str(len(requests))}],
                                          **({"nextPageToken": "next"} if len(requests) == 1 else {})}).encode())

    monkeypatch.setattr(factchecks, "build_opener", lambda *args: Opener())
    params = {"max_pages": 5, "page_size": 20, "timeout_seconds": 3, "delay_seconds": 0}
    assert len(list(factchecks.claim_pages("query", "hi", **params))) == 2
    assert all(key not in request.full_url and request.get_header("X-goog-api-key") == key
               for request in requests)
    assert "pageToken=next" in requests[1].full_url

    class Failure:
        def open(self, request, *, timeout):
            raise HTTPError(request.full_url, 403, key, None, io.BytesIO(key.encode()))

    monkeypatch.setattr(factchecks, "build_opener", lambda *args: Failure())
    with pytest.raises(factchecks.SearchError, match="HTTP 403") as caught:
        list(factchecks.claim_pages("query", "hi", **params))
    assert key not in str(caught.value) and caught.value.__suppress_context__


def test_review_language_and_claim_language_are_distinct(monkeypatch):
    monkeypatch.setenv("FACTCHECK_API_KEY", "test-only-credential")
    claims = [{"text": "Kya sarkar ne yeh faisla kiya hai", "claimReview": [{
        "url": "https://www.altnews.in/review", "publisher": {"name": "Alt News", "site": "www.altnews.in"},
        "languageCode": "en", "reviewDate": "2026-01-02T00:00:00Z", "textualRating": "False",
    }]}]
    row, = factchecks.review_records([claims], "hi")
    assert row["lang"] == "hi-Latn" and row["review_language"] == "en"
    assert row["publisher_domain"] == "altnews.in" and row["rating"] == "False"
    assert row["review_date"] == "2026-01-02T00:00:00Z"


def test_robots_and_xfact_checks_cover_redirect_targets(monkeypatch):
    fetcher = ArticleFetcher(config()["articles"])
    requested = []

    def get(url, limit, delay=0):
        requested.append(url)
        if url.endswith("/robots.txt"):
            return 200, "", b"User-agent: *\nDisallow: /restricted/*\n", "text/plain"
        if url.endswith("/go"):
            return 302, "/restricted/debunk", b"", ""
        if url.endswith("/linked"):
            return 302, "https://www.altnews.in/xfact?utm_medium=share", b"", ""
        return 302, "https://unapproved.example/", b"", ""

    monkeypatch.setattr(fetcher, "_get", get)
    with pytest.raises(ArticleRejected, match="robots_denied"):
        fetcher.fetch("https://www.altnews.in/go", set())
    with pytest.raises(ArticleRejected, match="xfact_article_overlap"):
        fetcher.fetch("https://www.altnews.in/linked", {url_key("http://altnews.in/xfact/")})
    with pytest.raises(ArticleRejected, match="publisher_not_approved"):
        fetcher.fetch("https://www.altnews.in/elsewhere", set())
    assert requested.count("https://www.altnews.in/robots.txt") == 1
    assert not any(word in url for url in requested for word in ("restricted", "/xfact", "unapproved"))


def test_extract_body_and_rating_without_verdict_badges():
    settings = config()
    policy = settings["articles"]["publishers"]["altnews.in"]
    html = f"""<meta name="author" content="Staff Writer"><article>
      <p class="verdict-badge">This story received a false verdict from all of our reporters on Tuesday.</p>
      <blockquote><p>This content was quoted from a social media post with no supporting evidence whatsoever.</p></blockquote>
      <p>{PASSAGE}</p></article>"""
    article = Article("https://altnews.in/sample", f'<body class="has-mobile-donate-bar">{html}</body>', policy)
    passage = extract_passage(article, "District registration records are destroyed", settings["articles"])
    assert passage["evidence"] == PASSAGE.split(" The application records")[0]
    assert passage["author"] == "Staff Writer"
    assert passage["evidence_section"] == "body_reasoning"
    row = review("example", rating="  FALSE  ")
    assert rating_label(row, settings["ratings"]) == REFUTES
    with pytest.raises(ArticleRejected, match="misleading_needs_review"):
        rating_label({**row, "rating": "भ्रामक"}, settings["ratings"])
    with pytest.raises(ArticleRejected, match="unknown_rating"):
        rating_label({**row, "rating": "not in table"}, settings["ratings"])


def test_transitive_groups_chronology_and_holds():
    settings = config()
    settings["split"] = {"dev_start": "2024-06-01", "test_start": "2025-01-01",
                         "held_out_publishers": ["factly.in"]}
    rows = [
        review("older"),
        review("excluded", host="factly.in"),
        review("train-copy", claim="CLAIM  links"),
        review("dev-copy", day="2024-08-01", claim="Claim links", orig_claim="Original links"),
        review("new-copy", day="2025-02-01", orig_claim="original LINKS", host="factly.in"),
        review("late", day="2025-02-01"),
        review("val", day="2024-08-01"),
    ]
    splits, drops = split_pairs(rows, settings["split"])
    assert {name: [row["id"] for row in rows] for name, rows in splits.items()} == {
        "train": ["older"], "dev": ["val"], "test_time": ["late"], "test_publisher": ["new-copy"],
    }
    assert drops == {"older_held_out_publisher": 1, "duplicate_or_cross_split_review": 2}
    balanced, groups = balance_train([review("s", label=SUPPORTS), review("r1"), review("r2"),
                                      review("hi", lang="hi")], 0.6, 42)
    assert len(balanced) == 3
    assert groups == [{"publisher": "altnews.in", "language": "hi", "labels": {REFUTES: 1, SUPPORTS: 0}}]


def test_pilot_reporting_checks_real_tsv_columns_and_optional_source(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTCHECK_API_KEY", "test-only-credential")
    settings = config()
    settings["references"] = reference_fixture(tmp_path)
    refs = read_references(settings["references"])
    assert refs.xfact_domains == {"altnews.in"}
    assert url_key("https://altnews.in/shared") in refs.xfact_urls
    assert url_key("https://altnews.in/page?id=2") != url_key("https://altnews.in/page?id=3")
    assert refs.matches({"orig_claim": " ORIGINAL XFACT_OOD "}) == ["xfact_ood"]

    class Fetcher:
        def fetch(self, url, blocked):
            assert "shared" not in url
            if url.endswith("/blocked"):
                raise ArticleRejected("robots_denied")
            canonical = '<link rel="canonical" href="/shared">' if url.endswith("/canonical") else ""
            return Article(url, f"{canonical}<article><p>{PASSAGE}</p></article>",
                           settings["articles"]["publishers"]["altnews.in"])

    rows = [review("good", lang="hi-Latn", claim="Kya district registration office closes permanently"), review("blocked"), review("shared"),
            review("duplicate", orig_claim="original xfact_ood"), review("unmapped", rating="unknown"),
            review("canonical", claim="District registration was canceled")]
    report = collect_dataset(settings, tmp_path / "pilot", 400, sources=rows, fetcher=Fetcher())
    assert report["reviews_seen"] == 6 and report["usable_pairs"] == 1
    assert report["collection_drops"] == {
        "robots_denied": 1, "xfact_article_overlap": 2, "reference_claim_overlap": 1, "unknown_rating": 1,
    }
    assert report["hinglish_candidates"] == 1 and report["hinglish_confirmed"] is None
    assert report["train_labels_before_balancing"] == report["train_labels_after_balancing"] == {
        REFUTES: 1, SUPPORTS: 0,
    }
    assert report["yield"]["publisher"]["altnews.in"]["usable"] == 1
    assert not (tmp_path / "pilot" / "indicclaimbuster.jsonl").exists()
    recovered, provenance = replay_reviews(tmp_path / "pilot")
    assert len(recovered) == 6 and provenance["original_manifest"]
    assert all("evidence" not in row for row in recovered)
    example = json.loads((tmp_path / "pilot" / "refutes_examples.jsonl").read_text(encoding="utf-8"))
    assert example == {"claim": rows[0]["claim"], "evidence": PASSAGE.split(" The application records")[0],
                       "label": REFUTES, "url": rows[0]["url"], "lang": "hi-Latn", "evidence_section": "body_reasoning"}


@pytest.mark.parametrize(("domain", "container", "header", "claim", "intro", "reasoning", "section"), [
    ("factly.in", 'class="entry-content"', "<p><strong>Fact:</strong></p>",
     "The viral video shows a railway accident in Delhi",
     "A viral video is being widely shared on social media claiming to show a railway accident in Delhi.",
     "According to the official railway report, this video was recorded at a training drill in Pune in 2022.",
     "findings"),
    ("altnews.in", 'class="article-body"', "<h3>निष्कर्ष</h3>",
     "वीडियो में दिल्ली में रेल दुर्घटना दिखाई गई है",
     "सोशल मीडिया पर एक वीडियो वायरल हो रहा है जिसमें दिल्ली में रेल दुर्घटना दिखाई गई है।",
     "रेल विभाग के मुताबिक दिल्ली रेल दुर्घटना का बताया गया यह वीडियो पुणे में प्रशिक्षण के दौरान बनाया गया था।",
     "conclusion"),
    ("newschecker.in", 'class="post-article-content"', "<h2>Fact Check/Verification</h2>",
     "वीडियो में दिल्ली में रेल दुर्घटना दिखाई गई है",
     "सोशल मीडिया पर एक वीडियो वायरल हो रहा है जिसमें दिल्ली में रेल दुर्घटना दिखाई गई है।",
     "रेल विभाग के मुताबिक दिल्ली रेल दुर्घटना का बताया गया यह वीडियो पुणे में प्रशिक्षण के दौरान बनाया गया था।",
     "findings"),
    ("vishvasnews.com", 'class="view-full"', "<h3>पड़ताल</h3>",
     "वीडियो में दिल्ली में रेल दुर्घटना दिखाई गई है",
     "सोशल मीडिया पर एक वीडियो वायरल हो रहा है जिसमें दिल्ली में रेल दुर्घटना दिखाई गई है।",
     "रेल विभाग के मुताबिक दिल्ली रेल दुर्घटना का बताया गया यह वीडियो पुणे में प्रशिक्षण के दौरान बनाया गया था।",
     "findings"),
    ("newsmeter.in", 'id="post-content-wrapper"', "<h6>Fact:</h6>",
     "The viral video shows a railway accident in Delhi",
     "A viral video is being widely shared on social media claiming to show a railway accident in Delhi.",
     "According to the official railway report, this video was recorded at a training drill in Pune in 2022.",
     "findings"),
])
def test_publisher_layouts_skip_rumour_and_return_reasoning(domain, container, header, claim, intro, reasoning, section):
    settings = config()["articles"]
    html = f"<article><p>{intro}</p></article><div {container}><p>{intro}</p>{header}<p>{reasoning}</p></div>"
    article = Article(f"https://{domain}/review", html, settings["publishers"][domain])
    result = extract_passage(article, claim, settings)
    assert result["evidence"] == reasoning
    assert result["evidence_section"] == section


def test_restatement_is_rejected_even_when_labelled_fact():
    settings = config()["articles"]
    claim = "The viral video shows a railway accident in Delhi at the central station"
    html = f"<article><h2>Fact</h2><p>{claim}.</p></article>"
    article = Article("https://altnews.in/review", html, settings["publishers"]["altnews.in"])
    with pytest.raises(ArticleRejected, match="claim_restatement"):
        extract_passage(article, claim, settings)


def test_corrected_titles_preserve_negation_and_require_support():
    settings = config()["title_support"]
    evidence = "The official register for Delhi contains only district notices and records no lockdown order in 2026."
    claim = "The Delhi government issued a lockdown order in 2026."
    title = "Fact check: The Delhi government did not issue a lockdown order in 2026"
    statement = title.split(": ", 1)[1]
    assert corrected_title(title, evidence, claim, settings) == statement
    assert corrected_title(title, statement + ".", claim, settings) is None
    sourced = statement + ". The official register lists district orders but omits any lockdown."
    assert corrected_title(title, sourced, claim, settings) == statement
    assert corrected_title("The Delhi government issued a lockdown order in 2026", evidence, claim, settings) is None
    assert corrected_title("Did the Delhi government issue a lockdown order?", evidence, claim, settings) is None
    assert corrected_title("Fact Check: Viral Claim", evidence, claim, settings) is None
    assert corrected_title("Fact Check: Claim that the Delhi lockdown order was issued is false",
                           evidence, claim, settings) is None
    assert corrected_title("The Delhi footage is AI-generated", evidence, claim, settings) == "The Delhi footage is AI-generated"


def test_policy_blocks_article_before_network(monkeypatch):
    fetcher = ArticleFetcher(config()["articles"], pilot=True)
    monkeypatch.setattr(fetcher, "_get", lambda *args: pytest.fail("Unexpected network call"))
    with pytest.raises(ArticleRejected, match="no_derivatives_permission"):
        fetcher.fetch("https://hindi.boomlive.in/review", set())
    with pytest.raises(ArticleRejected, match="dataset_permission_required"):
        fetcher.fetch("https://www.indiatoday.in/fact-check/review", set())
    with pytest.raises(ArticleRejected, match="outside_permitted_article_paths"):
        fetcher.fetch("https://www.pib.gov.in/FAQ_fact.aspx", set())



def test_factly_retains_its_fact_panel_but_skips_external_quotes():
    settings = config()["articles"]
    claim = "Delhi issued a new nationwide order closing every regional bank"
    evidence = "The official records show that the notices applied only to three local bank branch offices in Pune."
    html = (f'<article><div class="entry-content"><blockquote><p><strong>Claim:</strong> {claim}.</p>'
            f'<p><strong>Fact</strong> : {evidence}</p></blockquote>'
            '<blockquote><p>According to unofficial sources a video was actually filmed somewhere else.</p></blockquote>'
            '</div></article>')
    article = Article("https://factly.in/review", html, settings["publishers"]["factly.in"])
    passage = extract_passage(article, claim, settings)
    assert passage["evidence"] == evidence
    assert passage["evidence_section"] == "findings"


def test_pilot_round_robin_and_targeted_support_discovery(monkeypatch):
    settings = config()
    settings["collection"].update(
        searches=[{"publisher": "altnews.in", "language": "hi"},
                  {"publisher": "factly.in", "language": "en"}],
        support_queries={"en": ["true"], "hi": ["सच"]},
        general_per_true_query=2,
        true_query_enabled=True,
    )
    monkeypatch.setenv("FACTCHECK_API_KEY", "test-only-credential")

    def pages(query, lang, *, publisher, **kwargs):
        key = f"{publisher}-{lang}-{'query' if query else 'general'}"
        yield [{"text": f"{key}-{i}", "claimReview": [{
            "url": f"https://{publisher}/{key}-{i}", "publisher": {"site": publisher},
            "textualRating": "correct" if query else "false",
        }]} for i in range(6)]

    monkeypatch.setattr(factchecks, "claim_pages", pages)
    rows = list(factchecks.discover(settings["collection"], 6, pilot=True,
                                  publishers=settings["articles"]["publishers"]))
    assert [row["discovery_lane"] for row in rows] == ["general", "general", "true_query"] * 2
    assert [row["publisher_domain"] for row in rows if row["discovery_lane"] == "true_query"] == [
        "altnews.in", "factly.in",
    ]



def test_nested_related_links_are_removed_and_conclusion_beats_method():
    settings = config()["articles"]
    claim = "Football players in Assam were forced to wear a lungi"
    conclusion = "The Assam football footage actually comes from Bangladesh and shows a training session."
    html = f"""
    <main><p>According to the Assam football association this entirely unrelated text is from the sidebar.</p></main>
    <div class="view-full">
      <h2>Investigation</h2>
      <p>We uploaded the Assam football clip to InVID and ran a reverse image search using several screenshots.</p>
      <div class="related-articles"><ul><li><a href="/other">Fact Check: Another Assam football article!</a></li></ul></div>
      <p><a href="/also">A lengthy link to an unrelated Assam football review published last year.</a></p>
      <p>Fact Check: Other claims about the Assam football team were published in unrelated reports.</p>
      <p>Conclusion: {conclusion}</p>
    </div>
    """
    article = Article("https://vishvasnews.com/review", html, settings["publishers"]["vishvasnews.com"])
    result = extract_passage(article, claim, settings)
    assert result["evidence"] == conclusion
    assert result["evidence_section"] == "conclusion"
    assert result["extraction_counts"]["related_blocks_removed"] == 1
    assert result["extraction_counts"]["headline_or_link_text"] == 2


def test_unrelated_reasoning_and_generic_main_are_rejected():
    settings = config()["articles"]
    sentence = "The archive actually shows a harvest festival celebrated in Gujarat in spring."
    policy = settings["publishers"]["altnews.in"]
    with pytest.raises(ArticleRejected, match="off_topic_evidence"):
        extract_passage(Article("https://altnews.in/article", f"<article><p>{sentence}</p></article>", policy),
                        "A recording of a football protest at a school in Kashmir", settings)
    with pytest.raises(ArticleRejected, match="no_article_body"):
        extract_passage(Article("https://altnews.in/article", f"<main><p>{sentence}</p></main>", policy),
                        "The Gujarat harvest festival was canceled", settings)


def test_date_quantiles_and_pair_integrity(tmp_path):
    refs = read_references(reference_fixture(tmp_path))
    settings = config()
    settings["split"]["held_out_publishers"] = ["factly.in"]  # the fixture rows use Factly as the holdout
    rows = [review(f"news-{i}", day=f"2026-06-{i:02d}") for i in range(1, 11)]
    held = review("held", host="factly.in", day="2024-01-01")
    chronological = _date_cutoffs(rows + [held], settings["split"])
    splits, _ = split_pairs(rows + [held], chronological)
    assert [len(splits[name]) for name in ("train", "dev", "test_time", "test_publisher")] == [7, 1, 2, 1]
    parent = splits["train"][0]
    parent["article_title"] = "No school evacuation was ordered in Surat"
    parent["evidence"] = "The district records list a routine fire drill with classes resuming in the afternoon."
    splits["test_time"][0]["article_title"] = parent["article_title"]
    counts = _contrastive_pairs(splits, refs, settings["title_support"])
    assert counts["headline"] == 1
    derived = splits["train"][-1]
    assert derived["label"] == SUPPORTS and derived["evidence"] == parent["evidence"]
    assert derived["contrast_group_id"] == parent["contrast_group_id"] == parent["id"]
    assert all("correction_source" not in row for row in splits["test_time"])
    kept, _ = balance_train(splits["train"], 0.6, 42)
    assert parent in kept and derived in kept
    markers = settings["title_support"]["negation"]
    assert contains_negation(derived["claim"], markers)
    assert contains_negation("यह फ़ैसला नहीं हुआ", markers)
    assert contains_negation("The video isn't from Delhi", markers)
    assert not contains_negation("The notice came from Delhi", markers)



def test_vishvas_scope_excludes_repeated_articles_donations_and_caption_reposts():
    settings = config()["articles"]
    claim = "The football fixture in Assam was permanently moved to a new stadium"
    own = "The Assam football association confirmed that the fixture was moved only for one match."
    html = f"""
    <div class="repeated_article_area">
      <h1>Assam football fixture was rescheduled for one match</h1>
      <div class="view-full">
        <h2>Investigation</h2>
        <p>According to social media users, the Assam football fixture was permanently moved to another stadium.</p>
        <p>{own}</p>
        <div class="contribute"><p>Support independent journalism investigating Assam football and contribute today.</p></div>
      </div>
    </div>
    <div class="repeated_article_area">
      <h1>A different Assam football article</h1><div class="view-full">
        <h2>Conclusion</h2><p>The other Assam football fixture was actually canceled under a new directive.</p>
      </div>
    </div>
    """
    article = Article("https://vishvasnews.com/review", html, settings["publishers"]["vishvasnews.com"])
    passage = extract_passage(article, claim, settings)
    assert passage["evidence"] == own
    assert passage["extraction_counts"]["claim_restatement"] == 1
    no_title = html.replace("<h1>", "<h2>").replace("</h1>", "</h2>")
    with pytest.raises(ArticleRejected, match="no_article_body"):
        extract_passage(Article(article.url, no_title, article.policy), claim, settings)


def test_full_download_resumes_and_retries_only_transient_failures(tmp_path, monkeypatch):
    from verifact.experiments.factcheck_data import IncompleteCollection, is_transient, load_progress

    monkeypatch.setenv("FACTCHECK_API_KEY", "test-only-credential")
    settings = config()
    settings["references"] = reference_fixture(tmp_path)
    settings["independent_nli"]["enabled"] = True
    settings["collection"].update(max_transient_retries=0, retry_backoff_seconds=[0])
    policy = settings["articles"]["publishers"]["altnews.in"]
    calls = []
    flaky = {"down"}

    class Fetcher:
        def fetch(self, url, blocked):
            calls.append(url.rsplit("/", 1)[-1])
            if url.endswith("/denied"):
                raise ArticleRejected("robots_denied")
            if url.rsplit("/", 1)[-1] in flaky:
                raise ArticleRejected("fetch_failed")
            return Article(url, f"<article><p>{PASSAGE}</p></article>", policy)

    rows = [review(name, claim=f"District registration office {name} closes permanently")
            for name in ("one", "denied", "down", "two")]
    out = tmp_path / "full"
    try:
        collect_dataset(settings, out, 10, sources=rows, fetcher=Fetcher(), profile="full", prepare_candidates=True)
        raise AssertionError("an interrupted download must not build a dataset")
    except IncompleteCollection as exc:
        assert "1 articles failed transiently" in str(exc)
    assert not (out / "article_candidates.jsonl").exists()
    # The permanent rejection is remembered; the network failure is not.
    logged = [json.loads(line) for line in (out / "article_progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(entry["id"] for entry in logged) == ["denied", "one", "two"]
    assert sorted(load_progress(out / "article_progress.jsonl", logged[0]["identity"])) == ["denied", "one", "two"]
    with open(out / "article_progress.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"torn": ')  # simulate a crash mid-write

    calls.clear()
    flaky.clear()
    report = collect_dataset(settings, out, 10, sources=rows, fetcher=Fetcher(), profile="full",
                             prepare_candidates=True)
    assert calls == ["down"]
    assert report["reviews_with_windows"] == 3 and (out / "article_candidates.jsonl").exists()
    assert is_transient("article_http_503") and is_transient("article_http_429")
    assert not is_transient("article_http_404") and not is_transient("robots_denied") and not is_transient(None)


def test_retry_refetches_only_selected_failures_and_at_most_once(tmp_path, monkeypatch):
    from verifact.experiments.factcheck_data import prepare_retry

    monkeypatch.setenv("FACTCHECK_API_KEY", "test-only-credential")
    settings = config()
    settings["references"] = reference_fixture(tmp_path)
    settings["independent_nli"]["enabled"] = True
    policies = settings["articles"]["publishers"]
    calls, broken = [], {"f-empty", "f-403"}

    class Fetcher:
        def fetch(self, url, blocked):
            name = url.rsplit("/", 1)[-1]
            calls.append(name)
            if name in broken:
                raise ArticleRejected("article_http_403" if name == "f-403" else "no_candidate_windows")
            host = url.split("/")[2]
            return Article(url, f"<article><p>{PASSAGE}</p></article>", policies[host])

    rows = [review(name, host=host, claim=f"District registration office {name} closes permanently")
            for name, host in (("f-empty", "factly.in"), ("f-403", "factly.in"), ("f-ok", "factly.in"),
                               ("a-empty", "altnews.in"))]
    broken.add("a-empty")
    out = tmp_path / "full"
    run = lambda retry=None: collect_dataset(settings, out, 10, sources=rows, fetcher=Fetcher(),  # noqa: E731
                                             profile="full", prepare_candidates=True, retry=retry)
    run()
    retry = {"reasons": ["no_candidate_windows", "article_http_403"], "publishers": ["factly.in"], "max_rounds": 1}

    calls.clear()
    broken.discard("f-empty")  # the fix works for this page; the 403 stays
    report = run(retry)
    assert sorted(calls) == ["f-403", "f-empty"]  # altnews failure and the good page are kept
    assert report["retry"]["retried"] == {"no_candidate_windows": 1, "article_http_403": 1}
    assert report["reviews_with_windows"] == 2

    calls.clear()
    run(retry)  # f-403 already used its one retry
    assert calls == []

    progress = out / "article_progress.jsonl"
    with open(progress, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"identity": "other-old", "id": "x", "outcome": [None, "e", False]}) + "\n")
        handle.write(json.dumps({"identity": "older", "id": "y", "outcome": [None, "e", False]}) + "\n")
    try:
        prepare_retry(progress, "current", retry, {})
        raise AssertionError("mixed old settings must not be re-stamped")
    except ValueError:
        pass


def test_unclosed_factly_embed_keeps_the_article_and_other_sites_are_untouched():
    from verifact.data.factcheck_articles import extract_passage

    settings = load_config(CONFIG)
    crawl, windows = settings["articles"], settings["independent_nli"]["windows"]
    # The <figure> is never closed, so html.parser nests the findings inside it.
    html = ("<h1>Old warehouse fire video falsely linked to a temple</h1><article><div class='entry-content'>"
            "<figure class='wp-block-embed is-provider-youtube'><div class='wp-block-embed__wrapper'>player</div>"
            "<p>Fact: The viral video shows a warehouse fire in Ghaziabad in 2024 and is not from a temple in "
            "Bangladesh, according to a district fire officer and local news reports.</p>"
            "</div></article>")
    claim = "The video shows a temple in Bangladesh burning after an attack"
    factly = extract_passage(Article("https://factly.in/x", html, crawl["publishers"]["factly.in"]), claim, crawl,
                             windows=windows)
    assert any("warehouse fire in Ghaziabad" in window["text"] for window in factly["evidence_windows"])
    assert all("player" not in window["text"] for window in factly["evidence_windows"])
    # Without the Factly setting the old behaviour stands: the embed and its swallowed text are removed.
    try:
        extract_passage(Article("https://www.altnews.in/x", html, crawl["publishers"]["altnews.in"]), claim, crawl,
                        windows=windows)
        raise AssertionError("other publishers must keep the previous extraction")
    except ArticleRejected as exc:
        assert str(exc) == "no_candidate_windows"
