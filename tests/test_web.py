"""The web page (web/, M5): static checks that keep it within its Content-Security-Policy and free of
third-party resources and keys, plus the page logic's own tests (tests/web/logic.test.mjs) under Node."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from verifact.labels import NLI_LABELS

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
FILES = sorted(p for p in WEB.rglob("*") if p.is_file())
TEXT = {p.relative_to(WEB).as_posix(): p.read_text(encoding="utf-8") for p in FILES}
HTML = TEXT["index.html"]
VERDICTS = ["TRUE", "FALSE", "PARTLY VERIFIED", "UNVERIFIED"]      # pipeline/aggregate.py


def test_the_page_has_its_files_and_nothing_unexpected():
    assert set(TEXT) == {"index.html", "favicon.svg", "robots.txt", "assets/app.css", "assets/app.js",
                         "assets/logic.js"}


def test_no_third_party_resources_are_loaded():
    # Resources the browser loads: script src, link href (stylesheet/icon), img src, CSS url()/@import, fetch().
    for name, text in TEXT.items():
        for url in re.findall(r'<(?:script|link|img|iframe|source)\b[^>]*\b(?:src|href)="([^"]+)"', text):
            assert url.startswith("/") and not url.startswith("//"), (name, url)
        assert not re.search(r"url\(|@import", text), name        # no CSS-loaded fonts or images
        for url in re.findall(r"fetch\(\s*[\"'`]([^\"'`]+)", text):
            assert url.startswith("/") and not url.startswith("//"), (name, url)
    # The only absolute URLs are plain links the user may click (licence, source code) and the SVG namespace.
    allowed = {"https://creativecommons.org/licenses/by-sa/4.0/", "https://github.com/the-rogue-developer/verifact",
               "http://www.w3.org/2000/svg"}
    found = {url for text in TEXT.values() for url in re.findall(r"https?://[^\s\"'<>)`]+", text)}
    assert found <= allowed, found - allowed


def test_nothing_inline_that_the_csp_would_block():
    # script-src 'self' / style-src 'self': no inline <script> bodies, style attributes, <style> or on* handlers.
    for match in re.finditer(r"<script\b([^>]*)>(.*?)</script>", HTML, re.S):
        assert 'src="' in match.group(1) and not match.group(2).strip()
    assert "<style" not in HTML and not re.search(r"\sstyle=", HTML)
    assert not re.search(r"\son[a-z]+=", HTML)
    assert not re.search(r'(?:href|src)="\s*javascript:', HTML, re.I)


def test_no_api_key_and_no_html_injection_sinks():
    everything = "".join(TEXT.values()).lower()
    for word in ("x-api-key", "api_key", "apikey", "authorization"):
        assert word not in everything, word
    for name in ("assets/app.js", "assets/logic.js"):
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert sink not in TEXT[name], (name, sink)


def test_every_verdict_and_claim_label_has_plain_wording():
    logic = TEXT["assets/logic.js"]
    for verdict in VERDICTS:
        assert re.search(rf'"{verdict}": \{{tone: "\w+", en: "[^"]+", hi: "[^"]+"\}}', logic), verdict
    for label in NLI_LABELS:
        assert re.search(rf'"{label}": \{{tone: "\w+", en: "[^"]+"\}}', logic), label


def test_examples_are_the_ones_checked_against_the_live_api():
    # Each was sent to https://verifact-ritikesh.duckdns.org on 2026-12-06 and gave the expected verdict
    # (RESULTS.md, M5). "रांची बिहार की राजधानी है" is a known failure and must never be an example.
    examples = re.findall(r'data-example="([^"]+)"', HTML)
    assert examples == ["Ranchi is the capital of Jharkhand.", "Chandrayaan-3 failed to land on the Moon.",
                        "Water boils at 50 degrees Celsius at sea level.", "रांची झारखंड की राजधानी है।",
                        "Taj Mahal Mumbai mein hai."]
    assert "बिहार" not in HTML


def test_the_privacy_note_matches_the_server():
    from verifact.config import load_config

    serving = load_config(ROOT / "configs" / "serving.yaml")
    assert serving["cache"]["ttl_s"] == 24 * 3600
    assert "up to 24 hours" in HTML and "not written to any log" in HTML and "IP address" in HTML
    # The check log (M4): kept for a year (deploy.sh's retention), no text, no IP address.
    assert 'CHECKS_KEEP="${CHECKS_KEEP:-1 year}"' in (ROOT / "deploy" / "deploy.sh").read_text(encoding="utf-8")
    text = " ".join(HTML.split())
    assert "record of each check for up to a year" in text and "can't be turned back into its text" in text
    assert "That record holds no IP address" in text


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js (GitHub runners have it)")
def test_page_logic_under_node():
    result = subprocess.run(["node", "--test", str(ROOT / "tests" / "web" / "logic.test.mjs")],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_page_talks_only_to_verify_and_feedback():
    js = TEXT["assets/app.js"]
    assert sorted(set(re.findall(r"fetch\(\s*\"([^\"]+)\"", js))) == ["/feedback", "/verify"]
    # The vote never carries text from the page: feedbackBody builds it from the check_id, the rating,
    # the reason and the user's comment only.
    assert "feedbackBody(" in js and "JSON.stringify(body)" in js


def test_the_feedback_reasons_match_the_api():
    from verifact.store.feedback import REASONS

    found = re.findall(r'\["([a-z_]+)", "[^"]+"\]', TEXT["assets/logic.js"])
    assert tuple(found) == REASONS
    assert re.search(r"COMMENT_MAX_CHARS = 280;", TEXT["assets/logic.js"])
    assert 'maxlength="280"' in HTML


def test_the_feedback_consent_is_next_to_the_buttons_and_in_the_privacy_note():
    from verifact.config import load_config

    text = " ".join(HTML.split())
    block = text[text.index('id="feedback"'):text.index('id="feedback-more"')]
    assert "rate-up" in block and "rate-down" in block
    assert "Rating saves the claims found in your message" in block and "180 days" in block
    assert "Your IP address is not saved" in block and "180 दिनों" in block
    note = text[text.index("Your data"):]
    assert "Only if you rate a result" in note and "Aadhaar, PAN, UPI" in note
    assert "Google Colab or Kaggle" in note and "up to a year" in note
    deploy = (ROOT / "deploy" / "deploy.sh").read_text(encoding="utf-8")
    assert 'FEEDBACK_TEXT_KEEP="${FEEDBACK_TEXT_KEEP:-180 days}"' in deploy
    assert load_config(ROOT / "configs" / "serving.yaml")["feedback"]["pending_ttl_s"] == 24 * 3600


def test_the_readme_privacy_note_names_where_training_runs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    note = readme[readme.index("## Privacy"):readme.index("## Acknowledgements")]
    assert "Google Colab" in note and "Kaggle" in note and "180 days" in note and "1 year" in note
