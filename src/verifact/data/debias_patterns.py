"""Find indirect denials and repeat-then-debunk passages in fact-check text (Task 1.4).

Two passage types that models get wrong:

- An **indirect denial** says the claimed event never happened, without
  stating a different fact: "no such announcement was made", "RBI has not
  announced any plan", "दावा निराधार है". There is nothing to contradict word
  for word, so a model that looks for a conflicting fact says NEI or SUPPORTS.
- A **repeat-then-debunk** passage first restates the claim and then rejects
  it: "Posts claim X. This is false: the video is from 2019." It shares almost
  every word with the claim, so an overlap-driven model says SUPPORTS (the
  X-Fact snippet pattern).

Patterns are written as sequences of words and matched against the
casefolded word sequence from factcheck_reasoning._tokens, with single spaces
as word boundaries. This avoids regex ``\\b`` and ``\\w``, which break Hindi
words at vowel signs.
"""

from __future__ import annotations

import re
import unicodedata

from ..data.factcheck_reasoning import _tokens

_SENTENCE = re.compile(r"(?<=[.!?।॥])\s+")


def token_text(text: str) -> str:
    """The text as single-space-separated casefolded words, padded with spaces."""
    return f" {' '.join(_tokens(text))} "


class CueFinder:
    """A list of word-sequence patterns; each pattern is a regex over token_text."""

    def __init__(self, patterns: list[str]):
        self.patterns = [unicodedata.normalize("NFC", pattern) for pattern in patterns]
        self._compiled = [re.compile(f" (?:{pattern}) ") for pattern in self.patterns]

    def matches(self, text: str) -> list[int]:
        words = token_text(text)
        return [index for index, pattern in enumerate(self._compiled) if pattern.search(words)]

    def __call__(self, text: str) -> bool:
        return bool(self.matches(text))


def sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE.split(text) if part.strip()]


def restates_then_debunks(window: str, claim: str, coverage, debunk: CueFinder, contrast: CueFinder,
                          min_coverage: float) -> dict | None:
    """Whether a sentence restates the claim and the passage then rejects it.

    ``coverage(sentence, claim)`` is the share of the claim's content words in the sentence. The
    rejection is either a later sentence with a debunk cue, or the part of the restating sentence
    after a contrast marker ("but", "however", "लेकिन", "बल्कि").
    """
    parts = sentences(window)
    for index, sentence in enumerate(parts):
        share = coverage(sentence, claim)
        if share < min_coverage:
            continue
        if any(debunk(later) for later in parts[index + 1:]):
            return {"restated_sentence": index, "coverage": round(share, 4), "debunk": "later_sentence"}
        words = token_text(sentence)
        for pattern in contrast._compiled:
            found = pattern.search(words)
            if found and debunk(words[found.end():]):
                return {"restated_sentence": index, "coverage": round(share, 4), "debunk": "after_contrast"}
    return None
