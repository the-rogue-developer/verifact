"""Numbers in claims: find them, change them, or write the same value another way.

Used by the numeric challenge set (Task 1.4, evaluation only) and later by the
numeric debiasing data. It handles Latin and Devanagari digits, Indian and
international scale words ("50 lakh", "5 million", "पाँच लाख"), rupee forms
("₹500", "Rs 500", "500 रुपये") and a small set of number words.

Why the rewrites exist: a model, or a simple rule, could learn "the claim's
number does not appear in the evidence, so REFUTES". That rule fails when the
evidence writes the same value differently, which is common in Indian news
("50 lakh" in the claim, "5 million" in the source). Rewritten SUPPORTS rows
make that shortcut visible.

Words are found as runs of Latin or Devanagari letters, never with regex
``\\w``: Python's ``\\w`` does not match Hindi vowel signs, so it would split
"हज़ार" or "पाँच" in the middle (see retrieval/bm25.py).
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass

DEVANAGARI_DIGITS = "०१२३४५६७८९"
_TO_LATIN = str.maketrans(DEVANAGARI_DIGITS, "0123456789")
_TO_DEVANAGARI = str.maketrans("0123456789", DEVANAGARI_DIGITS)
NUKTA = "़"

# Scale words, looked up without the nukta (हज़ार/हजार, करोड़/करोड).
SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
          "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000, "billion": 1_000_000_000,
          "सौ": 100, "हजार": 1_000, "लाख": 100_000, "करोड": 10_000_000, "मिलियन": 1_000_000, "अरब": 1_000_000_000}
# Number words. "one"/"एक" and "दो" are left out on purpose: "एक" also means "a" and "दो" also
# means "give", so a bare word is only read as a number when a scale word follows it.
EN_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
            "seventy": 70, "eighty": 80, "ninety": 90}
HI_WORDS = {"तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
            "ग्यारह": 11, "बारह": 12, "बीस": 20, "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पचास": 50, "साठ": 60,
            "सत्तर": 70, "अस्सी": 80, "नब्बे": 90}
COEFFICIENT_WORDS = {**EN_WORDS, **HI_WORDS, "one": 1, "a": 1, "एक": 1, "दो": 2, "डेढ़": 1.5, "ढाई": 2.5}
EN_RENDER = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
             11: "eleven", 12: "twelve"}
HI_RENDER = {2: "दो", 3: "तीन", 4: "चार", 5: "पांच", 6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस",
             11: "ग्यारह", 12: "बारह"}

_DIGIT = "[0-9०-९]"
_NUMBER = re.compile(rf"(?:(?P<cur>₹|Rs\.?|INR)\s?)?(?P<num>{_DIGIT}+(?:,{_DIGIT}+)*(?:\.{_DIGIT}+)?)"
                     r"(?:\s?(?P<scale>hundred|thousand|lakhs?|lac|million|crores?|billion"
                     r"|हज़ार|हजार|लाख|करोड़|करोड|मिलियन|अरब)(?![A-Za-zऀ-ॣ॰-ॿ]))?"
                     r"(?:\s?(?P<cursuf>rupees?|रुपये|रुपए|रुपया)(?![A-Za-zऀ-ॣ॰-ॿ]))?",
                     re.IGNORECASE)
# A word is a run of Latin letters or of Devanagari letters and signs (digits and dandas excluded).
_WORD = re.compile(r"[A-Za-z]+|[ऀ-ॣ॰-ॿ]+")
_CURRENCY_WORDS = {"rupee", "rupees", "रुपये", "रुपए", "रुपया"}
_ORDINAL = re.compile(r"(?:st|nd|rd|th|वें|वां|वीं|वा|वी)(?![A-Za-zऀ-ॣ॰-ॿ])", re.IGNORECASE)


@dataclass(frozen=True)
class Number:
    start: int
    end: int
    text: str
    value: float
    kind: str        # "year", "int" or "decimal"
    script: str      # "latin", "devanagari" or "words"
    scale: str | None
    currency: bool
    indian_grouping: bool
    hedged: bool = False


def _plain(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold().replace(NUKTA, "")


def _scale_value(word: str | None) -> int:
    return SCALES[_plain(word)] if word else 1


def to_latin(text: str) -> str:
    return text.translate(_TO_LATIN)


def _hedged(text: str, start: int, end: int, hedges: dict) -> bool:
    before = " ".join(_WORD.findall(text[max(0, start - 40):start])[-3:]).casefold()
    # "पाँच लाख रुपये तक" (up to five lakh rupees): look past a currency word for the hedge.
    following = [word for word in _WORD.findall(text[end:end + 40]) if _plain(word) not in _CURRENCY_WORDS]
    after = " ".join(following[:2]).casefold()
    return (any(before.endswith(phrase) for phrase in hedges.get("before", []))
            or any(after.startswith(phrase) for phrase in hedges.get("after", []))
            or text[end:end + 1] == "+")


def find_numbers(text: str, hedges: dict | None = None, *, words: bool = True) -> list[Number]:
    """Numbers written with digits, and word numbers that carry a scale ("two million", "पाँच लाख").

    Digits glued to letters ("5G", "COVID-19", "G20"), ordinals ("21st", "5वें"), ranges ("10-15")
    and parts of dates such as "12/05" are skipped: changing them does not make a clean false claim.
    """
    hedges = hedges or {}
    found = []
    for match in _NUMBER.finditer(text):
        start, end = match.span()
        before = text[start - 1:start]
        after = text[end:end + 1]
        # Devanagari vowel signs are not isalnum(), so "टी20" (T20) needs the explicit range check.
        glued = bool(before) and (before.isalnum() or "ऀ" <= before <= "ॿ")
        if ((glued or before in {"-", "–", "/", ".", ":"}) and not match.group("cur")) or \
                (after and (after.isalpha() and not match.group("scale") and not match.group("cursuf")
                            and after.isascii())) or after in {"-", "–", "/", ":"} and text[end + 1:end + 2].isdigit():
            continue
        if _ORDINAL.match(text, match.end("num")) and not match.group("scale"):
            continue
        raw = match.group("num")
        digits = to_latin(raw).replace(",", "")
        try:
            base = float(digits)
        except ValueError:
            continue
        value = base * _scale_value(match.group("scale"))
        is_int = "." not in digits
        kind = ("year" if is_int and len(digits) == 4 and 1800 <= base <= 2099 and "," not in raw
                and not match.group("scale") and not (match.group("cur") or match.group("cursuf"))
                else "int" if is_int and value == int(value) else "decimal")
        found.append(Number(start, end, text[start:end], value, kind,
                            "devanagari" if any(char in DEVANAGARI_DIGITS for char in raw) else "latin",
                            match.group("scale"), bool(match.group("cur") or match.group("cursuf")),
                            bool(re.fullmatch(rf"{_DIGIT}{{1,2}}(?:,{_DIGIT}{{2}})+,{_DIGIT}{{3}}", raw)),
                            _hedged(text, start, end, hedges)))
    if words:
        tokens = list(_WORD.finditer(text))
        for index, token in enumerate(tokens[:-1]):
            coefficient = COEFFICIENT_WORDS.get(_plain(token.group()))
            scale = _plain(tokens[index + 1].group())
            if coefficient is None or scale not in SCALES:
                continue
            start, end = token.start(), tokens[index + 1].end()
            if any(number.start <= start < number.end for number in found):
                continue
            value = coefficient * SCALES[scale]
            found.append(Number(start, end, text[start:end], value, "int" if value == int(value) else "decimal",
                                "words", tokens[index + 1].group(), False, False, _hedged(text, start, end, hedges)))
    return sorted(found, key=lambda number: number.start)


def _standalone_word_values(text: str) -> set[float]:
    return {float(value) for token in _WORD.findall(text)
            if (value := {**EN_WORDS, **HI_WORDS}.get(_plain(token))) is not None}


def values(text: str) -> set[float]:
    """Every value the text states, in any script or form (used by the value-matching rule)."""
    return {number.value for number in find_numbers(text)} | _standalone_word_values(text)


def digit_strings(text: str) -> set[str]:
    """Digit runs as written, without thousands separators; Latin and Devanagari stay distinct."""
    return {match.group("num").replace(",", "") for match in _NUMBER.finditer(text)}


def number_tokens(text: str) -> set[str]:
    """Numbers as written: digit runs plus number words ("three", "तीन"), without any normalising."""
    words = {_plain(token) for token in _WORD.findall(text) if _plain(token) in {**EN_WORDS, **HI_WORDS}}
    return digit_strings(text) | words


def string_rule(claim: str, evidence: str) -> str:
    """REFUTES when a number in the claim, as written, is missing from the evidence (the shortcut to expose)."""
    from ..labels import REFUTES, SUPPORTS

    return REFUTES if number_tokens(claim) - number_tokens(evidence) else SUPPORTS


def value_rule(claim: str, evidence: str) -> str:
    """The same rule after normalising scripts, scale words and number words."""
    from ..labels import REFUTES, SUPPORTS

    claim_values = values(claim)
    return REFUTES if claim_values - values(evidence) else SUPPORTS


def _format(value: float, like: Number) -> str:
    """Write a value in the style of an existing number (script, separators, decimals)."""
    if value == int(value):
        text = f"{int(value):d}"
        if like.indian_grouping and len(text) > 3:
            head, tail = text[:-3], text[-3:]
            groups = []
            while len(head) > 2:
                groups.insert(0, head[-2:])
                head = head[:-2]
            text = ",".join([head, *groups, tail]) if head else ",".join([*groups, tail])
        elif "," in like.text and len(text) > 3:
            text = f"{int(value):,d}"
    else:
        decimals = len(to_latin(like.text).split(".")[-1]) if "." in like.text else 1
        text = f"{value:.{max(1, decimals)}f}".rstrip("0").rstrip(".")
    return text.translate(_TO_DEVANAGARI) if like.script == "devanagari" else text


def _coefficient(number: Number) -> float:
    return number.value / _scale_value(number.scale)


def _replace(text: str, number: Number, new: str) -> str:
    return text[:number.start] + new + text[number.end:]


def perturbed_value(number: Number, rng: random.Random, settings: dict) -> float | None:
    """A clearly different value: years move by a few years, counts by a whole factor."""
    if number.kind == "year":
        low, high = settings["year_shift"]
        shift = rng.randint(low, high) * rng.choice((-1, 1))
        new = number.value + shift
        if not settings["min_year"] <= new <= settings["max_year"]:
            new = number.value - shift
        return new if settings["min_year"] <= new <= settings["max_year"] else None
    coefficient = _coefficient(number)
    if coefficient <= 0:
        return None
    factor = rng.choice(settings["count_factors"])
    new = coefficient * factor if rng.random() < 0.5 or coefficient / factor < 1 else coefficient / factor
    if number.kind == "int" and new != int(new):
        new = coefficient * factor
    return new * _scale_value(number.scale) if new != coefficient else None


def _render_scaled(number: Number, value: float) -> str:
    """Write a new value with the number's own scale word, currency and script."""
    coefficient = value / _scale_value(number.scale)
    if number.script == "words":
        digits = f"{int(coefficient)}" if coefficient == int(coefficient) else f"{coefficient:g}"
        return f"{digits} {number.scale}"
    match = _NUMBER.fullmatch(number.text)
    start, end = match.span("num")
    return number.text[:start] + _format(coefficient, number) + number.text[end:]


def perturb_claim(claim: str, evidence: str, rng: random.Random, settings: dict) -> dict | None:
    """Change one number the evidence confirms so that the claim becomes false.

    Only unhedged numbers whose value appears in the evidence are changed ("over 100" can stay true
    when 100 becomes 50), and the new value must not appear anywhere in the evidence.
    """
    stated = values(evidence)
    numbers = [number for number in find_numbers(claim, settings["hedges"])
               if not number.hedged and number.value in stated]
    rng.shuffle(numbers)
    for number in numbers:
        for _ in range(settings["attempts"]):
            new = perturbed_value(number, rng, settings)
            if new is None or new in stated or new == number.value:
                continue
            text = _replace(claim, number, _render_scaled(number, new))
            return {"claim": text, "original_number": number.text, "new_number": _render_scaled(number, new),
                    "number_kind": number.kind}
    return None


def _trim(value: float) -> str:
    return f"{int(value)}" if value == int(value) else f"{value:g}"


def same_value_forms(number: Number, hindi: bool) -> list[tuple[str, str]]:
    """Other ways to write the same value, each tagged with its kind.

    Every form changes the digit string (another script, another scale, or a word), so the
    digit-matching rule calls the rewritten claim REFUTES although it is still true.
    """
    forms = []
    value = number.value
    if number.script in {"latin", "devanagari"} and hindi:
        swapped = (number.text.translate(_TO_LATIN) if number.script == "devanagari"
                   else number.text.translate(_TO_DEVANAGARI))
        forms.append(("script", swapped))
    if number.kind != "year" and value >= 100_000 and value == int(value):
        lakh = "लाख" if hindi else "lakh"
        crore = "करोड़" if hindi else "crore"
        million = "मिलियन" if hindi else "million"
        options = [f"{_trim(value / 100_000)} {lakh}" if value < 10_000_000 else f"{_trim(value / 10_000_000)} {crore}"]
        if value >= 1_000_000:  # "0.23 million" is not how anyone writes 2.3 lakh
            options.append(f"{_trim(value / 1_000_000)} {million}")
        if number.scale or number.script == "words":
            options.append(f"{int(value):,d}")
        rupee_before = number.currency and number.text.lstrip().startswith(("₹", "Rs", "INR"))
        for option in options:
            if option.split()[0] != _trim(_coefficient(number)) or option.split()[-1] != (number.scale or ""):
                text = (f"₹{option}" if rupee_before else f"{option} रुपये" if number.currency and hindi
                        else f"{option} rupees" if number.currency else option)
                forms.append(("scale", text))
    elif (number.kind == "int" and 1_000 <= value < 100_000 and value % 1_000 == 0 and not number.scale
          and not number.currency):
        forms.append(("scale", f"{_trim(value / 1_000)} {'हज़ार' if hindi else 'thousand'}"))
    if number.kind == "int" and not number.scale and not number.currency and int(value) in EN_RENDER \
            and number.script != "words":
        forms.append(("word", (HI_RENDER if hindi else EN_RENDER)[int(value)]))
    return [(kind, text) for kind, text in dict.fromkeys(forms) if text != number.text]


def rewrite_claim(claim: str, evidence: str, rng: random.Random, settings: dict) -> dict | None:
    """Write one evidence-confirmed number in the claim another way, keeping its value."""
    hindi = any("ऀ" <= char <= "ॿ" for char in claim)
    stated = values(evidence)
    numbers = [number for number in find_numbers(claim, settings["hedges"]) if number.value in stated]
    rng.shuffle(numbers)
    for number in numbers:
        forms = same_value_forms(number, hindi)
        if forms:
            kind, text = rng.choice(forms)
            return {"claim": _replace(claim, number, text), "original_number": number.text, "new_number": text,
                    "rewrite_kind": kind}
    return None
