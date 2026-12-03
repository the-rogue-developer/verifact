"""Google ClaimReview discovery. Raw API responses and credentials stay in memory."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict, deque
from itertools import cycle
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from ..experiments.training_data import claim_key
from ..preprocess.langid import detect_language
from .factcheck_articles import NoRedirect, publisher_domain, review_url, url_key

API = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


class SearchError(Exception):
    """An API failure with no response body, URL, query, or credential."""


def api_key() -> str:
    key = os.environ.get("FACTCHECK_API_KEY", "").strip()
    if not key:
        raise SearchError("Set FACTCHECK_API_KEY in the environment of this terminal.")
    return key


def claim_pages(query: str, lang: str, *, publisher: str = "", max_pages: int, page_size: int,
                timeout_seconds: float, delay_seconds: float):
    key = api_key()
    params = {"pageSize": page_size}
    if query:
        params["query"] = query
    if lang:
        params["languageCode"] = lang
    if publisher:
        params["reviewPublisherSiteFilter"] = publisher
    opener = build_opener(NoRedirect())
    tokens = set()
    for _ in range(max_pages):
        request = Request(f"{API}?{urlencode(params)}", headers={"X-Goog-Api-Key": key})
        try:
            with opener.open(request, timeout=timeout_seconds) as response:
                data = json.load(response)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            raise SearchError(f"Google Fact Check Tools API returned HTTP {code}.") from None
        except (URLError, OSError, ValueError):
            raise SearchError("Google Fact Check Tools API returned no usable response.") from None
        if not isinstance(data, dict) or not isinstance(data.get("claims", []), list):
            raise SearchError("Google Fact Check Tools API returned an unexpected response.")
        yield data.get("claims", [])
        token = data.get("nextPageToken")
        if not token or token in tokens:
            break
        tokens.add(token)
        params["pageToken"] = token
        time.sleep(delay_seconds)


def review_records(pages, fallback_language: str):
    key = api_key()
    for claims in pages:
        for claim in claims:
            text = (claim.get("text") or "").strip()
            original = (claim.get("orig_claim") or "").strip()
            for review in claim.get("claimReview") or []:
                publisher = review.get("publisher") or {}
                url = review_url(review.get("url") or "")
                domain = publisher_domain(publisher.get("site") or url)
                review_language = review.get("languageCode") or fallback_language
                values = (claim_key(text), url_key(url), domain, review.get("reviewDate") or "")
                # Distinct claims in the same article may each need their own evidence.
                identity = hashlib.sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).hexdigest()
                row = {"id": f"google-factcheck-{identity}", "claim": text, "orig_claim": original,
                       "lang": detect_language(text), "review_language": review_language,
                       "title": review.get("title") or "", "rating": review.get("textualRating") or "", "publisher": publisher.get("name") or domain,
                       "publisher_domain": domain, "url": url, "review_date": review.get("reviewDate") or "",
                       "source": "google-factcheck"}
                if any(key in value for value in row.values()):
                    raise SearchError("Google returned an unexpected credential in a review field.")
                yield row


def discover(config: dict, limit: int, *, pilot: bool = False, publishers: dict | None = None):
    def source(spec):
        language = spec.get("language", "")
        pages = claim_pages(spec.get("query", ""), language, publisher=spec.get("publisher", ""),
                            max_pages=config["max_pages"], page_size=config["page_size"],
                            timeout_seconds=config["timeout_seconds"], delay_seconds=config["delay_seconds"])
        yield from review_records(pages, language)

    def round_robin(streams):
        streams = deque(map(iter, streams))
        while streams:
            stream = streams.popleft()
            row = next(stream, None)
            if row is not None:
                streams.append(stream)
                yield row

    strata = defaultdict(list)
    for spec in config["searches"]:
        strata[spec.get("publisher", ""), spec.get("language", "")].append(source(spec))
    general = round_robin(round_robin(streams) for streams in strata.values())
    true_queries = []
    if pilot and publishers and config.get("true_query_enabled", True):
        for (publisher, language) in strata:
            if publisher and language in config["support_queries"]:
                for query in config["support_queries"][language]:
                    true_queries.append(source({"publisher": publisher, "language": language, "query": query}))

    targeted = round_robin(true_queries)
    if limit < 1:
        return
    seen = set()
    active = {"general": general, "true_query": targeted}
    schedule = ["general"] * max(1, config.get("general_per_true_query", 3)) + ["true_query"]
    for lane in cycle(schedule):
        if not active:
            break
        if lane not in active:
            continue
        for row in active[lane]:
            policy = (publishers or {}).get(row["publisher_domain"])
            if pilot and publishers is not None and (not policy or policy.get("disabled_reason")):
                continue
            key = (claim_key(row["claim"]), url_key(row["url"]), row["publisher_domain"])
            if key not in seen:
                seen.add(key)
                yield {**row, "discovery_lane": lane}
                break
        else:
            active.pop(lane)
        if len(seen) >= limit:
            break


def discover_all(config: dict, publishers: dict, languages=("en", "hi")):
    """Every review of every enabled publisher and language, with no search query (full collection)."""
    seen = set()
    for host, policy in publishers.items():
        if policy.get("disabled_reason"):
            continue
        for language in languages:
            pages = claim_pages("", language, publisher=host, max_pages=config["full_max_pages"],
                                page_size=config["full_page_size"], timeout_seconds=config["timeout_seconds"],
                                delay_seconds=config["delay_seconds"])
            for row in review_records(pages, language):
                key = (claim_key(row["claim"]), url_key(row["url"]), row["publisher_domain"])
                if key not in seen:
                    seen.add(key)
                    yield {**row, "discovery_lane": "full"}
