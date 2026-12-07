"""The feedback scrubber (M4, PR B): what it removes, and the near-misses it must leave alone."""

from __future__ import annotations

import re

import pytest

from verifact.privacy.scrub import scrub, verhoeff_check_digit, verhoeff_valid

AADHAAR = "23456789012" + verhoeff_check_digit("23456789012")          # passes Aadhaar's check digit
NOT_AADHAAR = AADHAAR[:-1] + str((int(AADHAAR[-1]) + 1) % 10)           # the same, one digit off
DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")


def spaced(number: str, sep: str = " ") -> str:
    return sep.join([number[:4], number[4:8], number[8:]])


@pytest.mark.parametrize("text, expected, kind", [
    ("mail ramesh.kumar+news@gmail.com now", "mail [EMAIL] now", "email"),
    ("write to info@example.co.in.", "write to [EMAIL].", "email"),
    ("see https://example.com/a?b=c.", "see [URL].", "url"),
    ("(link: http://bit.ly/3xYz)", "(link: [URL])", "url"),
    ("visit www.example.org/page, then", "visit [URL], then", "url"),
    ("on facebook.com/ramesh.kumar ok", "on [URL] ok", "url"),
    ("bare domain example.com here", "bare domain [URL] here", "url"),
    ("the site pib.gov.in says", "the site [URL] says", "url"),
    ("order at amazon.in/dp/B0XYZ now", "order at [URL] now", "url"),
    ("pay to ramesh@okhdfcbank now", "pay to [UPI] now", "upi"),
    ("UPI 9876543210@ybl.", "UPI [UPI].", "upi"),
    ("follow @ramesh_k99 for news", "follow [HANDLE] for news", "handle"),
    ("(@some.user)", "([HANDLE])", "handle"),
    ("PAN ABCPK1234F of the man", "PAN [ID] of the man", "pan"),
    ("call 9876543210 now", "call [PHONE] now", "phone"),
    ("call +91 98765 43210 now", "call [PHONE] now", "phone"),
    ("call +91-98765-43210", "call [PHONE]", "phone"),
    ("call 0091 9876543210", "call [PHONE]", "phone"),
    ("call (+91) 987-654-3210", "call [PHONE]", "phone"),
    ("call 919876543210", "call [PHONE]", "phone"),
    ("call 09876543210", "call [PHONE]", "phone"),
    ("call 9876 543 210", "call [PHONE]", "phone"),
    ("office 0651-2345678", "office [PHONE]", "phone"),
    ("office (0651) 2345678", "office [PHONE]", "phone"),
    ("office 011 23456789", "office [PHONE]", "phone"),
    ("UK +44 20 7946 0958 office", "UK [PHONE] office", "phone"),
    (f"Aadhaar {AADHAAR} done", "Aadhaar [ID] done", "aadhaar"),
    (f"Aadhaar {spaced(AADHAAR)} done", "Aadhaar [ID] done", "aadhaar"),
    (f"Aadhaar {spaced(AADHAAR, '-')}.", "Aadhaar [ID].", "aadhaar"),
])
def test_removes_contact_details_and_ids(text, expected, kind):
    result = scrub(text)
    assert result.text == expected
    assert result.counts == {kind: 1}


@pytest.mark.parametrize("text", [
    # big numbers with digit grouping (the user's example), amounts, counts
    "1,40,00,00,000 people live in India.",
    "India has 1,40,00,00,000 लोग.",
    "The scheme costs ₹1,50,000 per family.",
    "The scheme costs Rs. 1,50,00,000.",
    "Population 3,000,000 in 2011.",
    "700 crore rupees were spent.",
    # years, dates, times, percentages, decimals, ranges
    "In 2024 the bridge collapsed.",
    "The years 2019, 2020 and 2021 were hot.",
    "India became independent on 15-08-1947.",
    "Independence day is 15/08/1947.",
    "The meeting is at 10:30 on 01-01-2020.",
    "Turnout was 99.9% and growth 7.25 per cent.",
    "Between 1947-1950 the constitution was written.",
    "Pi is 3.14159265358979.",
    # amounts that look like a phone or an Aadhaar number
    "The fine is Rs 9876543210.",
    "The budget is ₹6000000000.",
    "A loan of INR 7000000000 was approved.",
    # a 12-digit number that fails the Verhoeff check (not an Aadhaar number)
    f"Account {NOT_AADHAAR} is fake.",
    f"Order {spaced(NOT_AADHAAR)} is fake.",
    # short numbers, codes and words that look like the patterns
    "COVID-19 vaccine 2 doses, 5G towers, PIN code 834001.",
    "Call 100 or 112 in an emergency.",
    "Train 12345 leaves at 06:15.",
    "Lowercase abcpk1234f is not a PAN.",
    "e.g. Rs.500, U.S. and Mr.Modi are not links.",
    "He lives in Delhi.in 2020 he moved.",          # a missing space after a full stop, not a domain
    "Meet me @ 5pm.",
    "Ranchi is the capital of Jharkhand.",
    "रांची झारखंड की राजधानी है।",
    "Taj Mahal Mumbai mein hai.",
])
def test_near_misses_are_kept(text):
    result = scrub(text)
    assert result.text == text
    assert result.counts == {}


def test_devanagari_digits_are_matched():
    phone = "9876543210".translate(DEVANAGARI)
    aadhaar = spaced(AADHAAR).translate(DEVANAGARI)
    result = scrub(f"इस नंबर {phone} पर कॉल करें, आधार {aadhaar} है।")
    assert result.text == "इस नंबर [PHONE] पर कॉल करें, आधार [ID] है।"
    assert result.counts == {"phone": 1, "aadhaar": 1}


def test_devanagari_numbers_that_are_not_phones_are_kept():
    for text in ["२०२४ में पुल गिरा।", "भारत में १,४०,००,००,००० लोग हैं।", "१५-०८-१९४७ को आज़ादी मिली।"]:
        assert scrub(text).text == text


def test_hindi_text_around_a_detail_is_untouched():
    # A vowel sign right after the detail: a \w-based pattern would cut the word here (CLAUDE.md).
    text = "मुझे ramesh@gmail.comपर लिखें और 9876543210पे कॉल करें"
    assert scrub(text).text == "मुझे [EMAIL]पर लिखें और [PHONE]पे कॉल करें"


def test_several_kinds_and_counts():
    text = (f"Forwarded: call 9876543210 or 9123456789, mail a@b.com, pay ramu@ybl, see bit.ly/abc, "
            f"Aadhaar {AADHAAR}, PAN ABCPK1234F, ask @admin.")
    result = scrub(text)
    assert result.counts == {"phone": 2, "email": 1, "upi": 1, "url": 1, "aadhaar": 1, "pan": 1, "handle": 1}
    assert not re.search(r"[0-9]{6,}", result.text)
    assert result.changed


def test_the_values_never_reach_the_counts():
    result = scrub("call 9876543210")
    assert "9876543210" not in repr(result.counts)


def test_empty_and_none():
    assert scrub("").text == "" and scrub(None).text == ""
    assert not scrub("plain").changed


def test_verhoeff():
    assert verhoeff_valid("2363")                       # the textbook example: 236 -> check digit 3
    assert verhoeff_check_digit("236") == "3"
    assert verhoeff_valid(AADHAAR) and not verhoeff_valid(NOT_AADHAAR)
    # About 1 in 10 random 12-digit numbers pass: that is the false-positive rate for unformatted numbers.
    passing = sum(verhoeff_valid(f"{n:012d}") for n in range(234567890000, 234567891000))
    assert 80 <= passing <= 120


def test_no_pattern_uses_backslash_w():
    source = (__import__("verifact.privacy.scrub", fromlist=["x"]).__file__)
    code = open(source, encoding="utf-8").read().split('"""', 2)[2]     # after the module docstring
    assert "\\w" not in code and "\\b" not in code
