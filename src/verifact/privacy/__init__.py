"""Privacy helpers (M4): removing personal details from text before it is stored."""

from .scrub import PLACEHOLDERS, ScrubResult, scrub

__all__ = ["PLACEHOLDERS", "ScrubResult", "scrub"]
