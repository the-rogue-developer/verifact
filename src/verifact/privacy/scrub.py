"""Remove contact details and ID numbers from text before it is stored (M4 feedback: claims and comments).

Each one found is replaced by a visible placeholder, so a reviewer sees that something was there and the
sentence still reads naturally ("call [PHONE] for the form"):

    [EMAIL]   e-mail addresses
    [URL]     links: http(s)://..., www...., and bare domains (see below)
    [UPI]     UPI IDs (name@bank, no dot after the @: ramesh@okhdfcbank, 9876543210@ybl)
    [HANDLE]  @handles
    [PHONE]   Indian mobiles (+91 / 0091 / 91 / 0 prefix, 10 digits starting 6-9, as 10 digits or grouped
              5-5, 3-3-4 or 4-3-3), landlines with an STD code (0651-2345678), international +numbers
    [ID]      Aadhaar numbers (12 digits that pass Aadhaar's Verhoeff check digit) and PAN (ABCDE1234F)

Names are kept on purpose: in fact-checking the named person IS the claim ("X died"), so removing them
would destroy the item (docs/plans/m4.md).

What is NOT removed, so that claims with numbers survive (tests/test_scrub.py has each as a near-miss):
  * numbers with Indian or Western digit grouping: "1,40,00,00,000 people", "₹1,50,000", "3,000,000";
  * years, dates, times, percentages, decimals: "2024", "15-08-1947", "10:30", "99.9%";
  * a 12-digit number that fails the Verhoeff check: every real Aadhaar passes it, 9 in 10 other
    12-digit numbers don't. (A mistyped Aadhaar is therefore kept; the trade-off is documented here.)
  * an amount right after ₹, Rs, Rs., INR or $, even if it looks like a phone or Aadhaar number;
  * a bare domain with a TLD that is also a word ("Delhi.in 2020", a missing space after a full stop):
    in/me/to/co/us/... count as links only with a path (amazon.in/x) or www./https://.
Known limit: an unformatted 10-digit number starting with 6-9 ("7000000000 people") is taken for a phone
number. Written as "7,00,00,00,000" or "700 crore" it survives. Leaking a phone number is the worse error.

Devanagari digits (०-९) are matched too: the patterns run on a copy where they are mapped to 0-9, one
character for one, so positions line up with the original text. No pattern uses \\w: in Python's re, \\w
stops at Devanagari vowel signs (CLAUDE.md), and every class here is spelled out in ASCII instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PLACEHOLDERS = {"email": "[EMAIL]", "url": "[URL]", "upi": "[UPI]", "handle": "[HANDLE]", "phone": "[PHONE]",
                "aadhaar": "[ID]", "pan": "[ID]"}

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")     # one character for one: same length

# A number's edges: no digit next to it, and no digit joined by a comma or point (1,40,00,00,000 / 3.14).
_NUM_START = r"(?<![0-9])(?<![0-9][.,])"
_NUM_END = r"(?![0-9])(?![.,][0-9])"

# Bare domains: TLDs that are not also common words count as links on their own; the others need a path.
_TLD_ALWAYS = ("co\\.in|gov\\.in|nic\\.in|ac\\.in|org\\.in|net\\.in|edu\\.in|res\\.in|co\\.uk|com\\.au|"  # longest first
               "com|org|net|edu|gov|info|io|ly|gl|xyz|app|news|online|site|live|link|page|biz|ai|tv")
_TLD_WITH_PATH = "in|me|to|co|us|be|is|it|at|am|do|so|no|my|id|uk|cc|fm"
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:" + _LABEL + r"\.)+[A-Za-z]{2,24}"
                         r"(?![A-Za-z0-9-])")),
    ("url", re.compile(r"(?i:https?://|www\.)[^\s<>\"']+")),
    ("url", re.compile(r"(?<![A-Za-z0-9@._-])(?:" + _LABEL + r"\.)+(?i:" + _TLD_ALWAYS + r")(?![A-Za-z0-9-])"
                       r"(?:/[^\s<>\"']*)?")),
    ("url", re.compile(r"(?<![A-Za-z0-9@._-])(?:" + _LABEL + r"\.)+(?i:" + _TLD_WITH_PATH + r")/[^\s<>\"']*")),
    ("upi", re.compile(r"(?<![A-Za-z0-9._-])[A-Za-z0-9._-]{2,256}@[A-Za-z][A-Za-z0-9]{1,63}"
                       r"(?![A-Za-z0-9@_-])(?!\.[A-Za-z0-9])")),
    ("handle", re.compile(r"(?<![A-Za-z0-9._%+@-])@[A-Za-z0-9_](?:[A-Za-z0-9_.]{0,28}[A-Za-z0-9_])?"
                          r"(?![A-Za-z0-9_])")),
    ("pan", re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z](?![A-Za-z0-9])")),
    ("phone", re.compile(_NUM_START + r"(?:\(?(?:\+|00)91\)?[ -]?|91[ -]?|0)?"
                         r"(?:[6-9][0-9]{9}|[6-9][0-9]{4}[ -][0-9]{5}|[6-9][0-9]{2}[ -][0-9]{3}[ -][0-9]{4}"
                         r"|[6-9][0-9]{3}[ -][0-9]{3}[ -][0-9]{3})" + _NUM_END)),
    ("aadhaar", re.compile(_NUM_START + r"[2-9][0-9]{3}([ -]?)[0-9]{4}\1[0-9]{4}" + _NUM_END)),
    ("phone", re.compile(_NUM_START + r"\(?0[1-9][0-9]{1,3}\)?[ -]?[0-9]{6,8}" + _NUM_END)),        # landline
    ("phone", re.compile(r"(?<![0-9A-Za-z+])\+[1-9][0-9]{0,2}(?:[ -]?[0-9]){6,14}" + _NUM_END)),    # +country
]

_URL_TRAILING = ".,;:!?)]}'\"।॥"
_CURRENCY_BEFORE = re.compile(r"(?:₹|(?<![A-Za-z])(?i:rs|inr)\.?|\$) ?$")

# Verhoeff check digit tables (the scheme Aadhaar numbers use for their last digit).
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    check = 0
    for i, ch in enumerate(reversed(digits)):
        check = _D[check][_P[i % 8][int(ch)]]
    return check == 0


def verhoeff_check_digit(digits: str) -> str:
    """The digit to append to ``digits`` so that the whole passes verhoeff_valid."""
    check = 0
    for i, ch in enumerate(reversed(digits)):
        check = _D[check][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[check])


@dataclass
class ScrubResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)     # kind -> how many were removed; never the values

    @property
    def changed(self) -> bool:
        return bool(self.counts)


def _keep(kind: str, match: re.Match, normalised: str) -> bool:
    """True when a match is a near-miss that must stay (see the module docstring)."""
    if kind not in ("aadhaar", "phone") or match.group(0).startswith("+"):
        return False
    if _CURRENCY_BEFORE.search(normalised[max(0, match.start() - 5):match.start()]):
        return True                                # an amount: "Rs 9876543210"
    return kind == "aadhaar" and not verhoeff_valid(re.sub(r"[ -]", "", match.group(0)))


def scrub(text: str | None) -> ScrubResult:
    """``text`` with personal details replaced by placeholders, and the count of each kind removed."""
    if not text:
        return ScrubResult(text or "")
    counts: dict[str, int] = {}
    for kind, pattern in _PATTERNS:
        normalised = text.translate(_DIGITS)
        pieces, last = [], 0
        for match in pattern.finditer(normalised):
            if _keep(kind, match, normalised):
                continue
            end = match.end()
            if kind == "url":                    # a full stop or bracket after a link is not part of it
                while end > match.start() and normalised[end - 1] in _URL_TRAILING:
                    end -= 1
            pieces += [text[last:match.start()], PLACEHOLDERS[kind]]
            last = end
            counts[kind] = counts.get(kind, 0) + 1
        if pieces:
            text = "".join(pieces) + text[last:]
    return ScrubResult(text, counts)
