"""Fetch permitted publisher text and select a candidate evidence passage."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .factcheck_reasoning import ArticleRejected, candidate_reasoning, select_reasoning


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def publisher_domain(value: str) -> str:
    """Normalize an exact hostname, without collapsing unrelated subdomains."""
    try:
        host = urlsplit(value if "://" in value else f"//{value}").hostname or ""
    except ValueError:
        return ""
    return host.rstrip(".").removeprefix("www.")


def review_url(value: str) -> str:
    """Keep article-identifying query parameters and discard common tracking tags."""
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        if (parts.scheme not in {"http", "https"} or not host or
                parts.username is not None or parts.port not in (None, 80 if parts.scheme == "http" else 443)):
            return ""
    except ValueError:
        return ""
    query = [(key, val) for key, val in parse_qsl(parts.query, keep_blank_values=True)
             if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid"}]
    return urlunsplit((parts.scheme, host.rstrip("."), parts.path or "/", urlencode(query), ""))


def url_key(value: str) -> str:
    url = review_url(value)
    if not url:
        return ""
    parts = urlsplit(url)
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit(("", publisher_domain(url), parts.path.rstrip("/"), query, ""))


@dataclass(frozen=True)
class Article:
    url: str
    html: str
    policy: dict


class ArticleFetcher:
    def __init__(self, config: dict, *, pilot: bool = False):
        self.config = config
        self.pilot = pilot
        self.user_agent = config["user_agent"]
        self.opener = build_opener(NoRedirect())
        self.robots = {}
        self.last_request = {}

    def _policy(self, url: str) -> dict:
        policy = self.config["publishers"].get(publisher_domain(url))
        if not policy or not policy.get("policy_url"):
            raise ArticleRejected("publisher_not_approved")
        if policy.get("disabled_reason"):
            raise ArticleRejected(policy["disabled_reason"])
        if policy.get("pilot_only") and not self.pilot:
            raise ArticleRejected("pilot_only_publisher")
        return policy

    def _get(self, url: str, limit: int, delay: float = 0) -> tuple[int, str, bytes, str]:
        host = publisher_domain(url)
        wait = max(delay, self.config["delay_seconds"]) - (time.monotonic() - self.last_request.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self.last_request[host] = time.monotonic()
        request = Request(url, headers={"User-Agent": self.user_agent})
        try:
            with self.opener.open(request, timeout=self.config["timeout_seconds"]) as response:
                body = response.read(limit + 1)
                if len(body) > limit:
                    raise ArticleRejected("response_too_large")
                return (response.status, response.headers.get("Location", ""), body,
                        response.headers.get("Content-Type", ""))
        except HTTPError as exc:
            with exc:
                return exc.code, exc.headers.get("Location", ""), b"", ""
        except (URLError, OSError, ValueError):
            raise ArticleRejected("fetch_failed") from None

    def _robots_for(self, url: str):
        from protego import Protego

        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self.robots:
            rules = self.robots[origin]
        else:
            rules = None
            target = origin + "/robots.txt"
            for _ in range(self.config["max_redirects"] + 1):
                try:
                    self._policy(target)
                    code, location, body, _ = self._get(target, self.config["max_robots_bytes"])
                except ArticleRejected:
                    break
                if code in {404, 410}:
                    rules = Protego.parse("")
                elif code == 200 and not body.lstrip().startswith(b"<"):
                    rules = Protego.parse(body.decode("utf-8-sig", errors="replace"))
                elif code in {301, 302, 303, 307, 308} and location:
                    target = review_url(urljoin(target, location))
                    if target:
                        continue
                break
            self.robots[origin] = rules
        if rules is None:
            raise ArticleRejected("robots_unavailable")
        if not rules.can_fetch(url, self.user_agent):
            raise ArticleRejected("robots_denied")
        return rules

    def fetch(self, url: str, blocked_urls: set[str]) -> Article:
        for _ in range(self.config["max_redirects"] + 1):
            if not url:
                raise ArticleRejected("invalid_review_url")
            if url_key(url) in blocked_urls:
                raise ArticleRejected("xfact_article_overlap")
            policy = self._policy(url)
            if policy.get("article_path") and not re.search(policy["article_path"], urlsplit(url).path):
                raise ArticleRejected("outside_permitted_article_paths")
            rules = self._robots_for(url)
            code, location, body, content_type = self._get(
                url, self.config["max_article_bytes"], rules.crawl_delay(self.user_agent) or 0,
            )
            if code in {301, 302, 303, 307, 308} and location:
                url = review_url(urljoin(url, location))
                continue
            if code != 200:
                raise ArticleRejected(f"article_http_{code}")
            if content_type.split(";", 1)[0].strip().lower() not in {"text/html", "application/xhtml+xml"}:
                raise ArticleRejected("article_not_html")
            encoding = re.search(r"charset\s*=\s*['\"]?([\w-]+)", content_type, re.I)
            try:
                html = body.decode(encoding[1] if encoding else "utf-8", errors="replace")
            except LookupError:
                raise ArticleRejected("article_encoding_unknown") from None
            return Article(url, html, policy)
        raise ArticleRejected("redirect_limit")


def extract_passage(article: Article, claim: str, config: dict, *, windows: dict | None = None) -> dict:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(article.html, "html.parser")
    author = soup.select_one('meta[name="author"]')
    author = author.get("content", "") if author else ""
    heading = soup.select_one("h1")
    title = heading.get_text(" ", strip=True) if heading else ""
    scope = soup
    scope_class = article.policy.get("article_scope_class")
    if scope_class and soup.find(class_=scope_class):
        wrapper = heading.find_parent(class_=scope_class) if heading is not None else None
        if wrapper is None:
            raise ArticleRejected("no_article_body")
        scope = wrapper
    embeds = article.policy.get("unclosed_embed_selector")
    if embeds:
        # Factly often leaves its video <figure> unclosed, so html.parser nests
        # the rest of the article inside it and the related-block filter (which
        # removes embeds) would delete the article text. Remove only the player
        # and keep whatever the figure swallowed.
        for block in scope.select(embeds):
            for player in block.select(article.policy["embed_player_selector"]):
                player.decompose()
            block.unwrap()
    related = 0
    for block in scope.select(config["related_selectors"]):
        if block.parent is not None:
            block.decompose()
            related += 1
    for noise in scope.select(config["skip_selectors"]):
        if noise.parent is None:
            continue
        # Factly wraps its own Claim/Fact panel in a blockquote. Other
        # blockquotes are usually reposts of the claim or embedded material.
        if (noise.name == "blockquote" and article.policy.get("fact_panel_in_blockquote")
                and any(re.fullmatch(r"\s*fact\s*:?\s*", tag.get_text(" ", strip=True), re.I)
                        for tag in noise.select("strong,b"))):
            continue
        noise.decompose()
    passage = (candidate_reasoning(scope, claim, article.policy, config, windows) if windows
               else select_reasoning(scope, claim, article.policy, config))
    passage["author"] = author
    if related:
        passage["extraction_counts"]["related_blocks_removed"] = related
    if title:
        passage["article_title"] = title
    canonical = soup.select_one('link[rel="canonical"][href]')
    if canonical:
        url = review_url(urljoin(article.url, canonical["href"]))
        if url:
            passage["canonical_article_url"] = url
    return passage
