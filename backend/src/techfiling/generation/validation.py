"""Deterministic checks of an ``LLMAnswer`` against its context: citations and numbers.

This module reports facts only. ``generator.decide`` turns them into ``Answered`` or ``Refused``,
so the policy can change without touching the checks.

Numbers in the answer are matched against the text of the *cited* chunks:
    literal:  same digits, ignoring ``$``, commas and sign (``$191,973 million`` = ``191,973``);
              if both sides have a known scale, the scales must agree (catches thousand/million slips).
    rescaled: value x scale equals source value x source scale, within the rounding of the answer's
              last digit (``$191.97 billion`` = ``191,973`` in a table "in millions").
Skipped: years (bare 1900-2099), days after a month name (``December 31``), numbers glued to letters
(``10-K``, ``S1``, ``COVID-19``) and footnote markers (``(1)``). ``calculation`` is display only and never checked.
"""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from techfiling.retrieval.models import RetrievedChunk

from .context import Context
from .models import LLMAnswer

MatchKind = Literal["literal", "rescaled"]

SCALES = {
    "thousand": Decimal(10) ** 3,
    "million": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12,
}

NUMBER = re.compile(
    r"""
    (?P<currency>\$\s?)?(?P<open>\()?-?\$?\s?
    (?P<int>\d{1,3}(?:,\d{3})+(?!\d)|\d+)
    (?P<frac>\.\d+)?
    (?P<close>\))?
    (?P<percent>\s?%)?
    (?:\s?(?P<scale>thousand|million|billion|trillion)s?\b)?
    """,
    re.VERBOSE | re.IGNORECASE,
)
REFERENCE = re.compile(r"\b(?:item|note|part|exhibit)\s$", re.IGNORECASE)
# Case-sensitive, so the verb "may" is not a month.
MONTH = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s$"
)


@dataclass(frozen=True)
class NumberMention:
    """A number as written: absolute digits, the scale word next to it (if any), and the text."""

    text: str
    digits: Decimal
    scale: Decimal | None
    percent: bool

    @property
    def tolerance(self) -> Decimal:
        """Half a unit of the last written digit, e.g. 191.97 -> 0.005, 192 -> 0.5."""
        exponent = int(self.digits.as_tuple().exponent)
        return Decimal(5) * Decimal(10) ** (exponent - 1)


@dataclass(frozen=True)
class NumberCheck:
    """One answer number and where it was found."""

    mention: NumberMention
    matched_in: str | None = None  # alias of the cited chunk that backs it
    how: MatchKind | None = None
    found_uncited: str | None = None  # alias of an uncited chunk that contains it

    @property
    def grounded(self) -> bool:
        return self.matched_in is not None


@dataclass(frozen=True)
class Verification:
    """Facts about one answer. ``failures()`` renders the problems as short messages."""

    valid_citations: list[str]
    invalid_citations: list[str]
    numbers: list[NumberCheck]

    @property
    def ungrounded(self) -> list[NumberCheck]:
        return [n for n in self.numbers if not n.grounded]

    def failures(self) -> list[str]:
        messages = [
            f"invalid citation {a!r} (not in the context)"
            for a in self.invalid_citations
        ]
        if not self.valid_citations:
            messages.append("no valid citation")
        for n in self.ungrounded:
            where = f"; found in uncited {n.found_uncited}" if n.found_uncited else ""
            messages.append(
                f"ungrounded number {n.mention.text!r} (not in the cited sources{where})"
            )
        return messages


def _is_skipped(text: str, match: re.Match[str]) -> bool:
    """Ids, references, footnote markers and years: numbers that are not values."""
    before, after = (
        text[: match.start("int")],
        text[match.end("frac") if match["frac"] else match.end("int") :],
    )
    if re.search(r"(?:[A-Za-z]-?|[\d.])$", before) or re.match(
        r"-?[A-Za-z\d]|\.\d", after
    ):
        return True  # glued: "S1", "COVID-19", "10-K", "2.5x", part of a longer number
    if REFERENCE.search(before):
        return True  # "Item 7", "Note 4"
    plain = not (
        "$" in match.group(0) or match["frac"] or match["percent"] or match["scale"]
    )
    if plain and match["open"] and match["close"] and len(match["int"]) <= 2:
        return True  # footnote marker "(1)"
    if plain and len(match["int"]) <= 2 and MONTH.search(before):
        return True  # day of a date: "December 31"
    return (
        plain and len(match["int"]) == 4 and 1900 <= int(match["int"]) <= 2099
    )  # a year


def find_numbers(text: str, *, skip_years: bool = True) -> list[NumberMention]:
    """Every number in ``text`` worth checking, in order."""
    mentions = []
    for match in NUMBER.finditer(text):
        if skip_years and _is_skipped(text, match):
            continue
        scale = match["scale"]
        mentions.append(
            NumberMention(
                text=match.group(0).strip(),
                digits=Decimal(match["int"].replace(",", "") + (match["frac"] or "")),
                scale=SCALES[scale.lower()] if scale else None,
                percent=bool(match["percent"]),
            )
        )
    return mentions


def units_scale(units: str | None) -> Decimal | None:
    """Scale of a table's units, e.g. ``dollars in millions`` -> 10**6; None if not stated."""
    if units and (
        match := re.search(r"thousand|million|billion|trillion", units, re.IGNORECASE)
    ):
        return SCALES[match.group(0).lower()]
    return None


def _source_numbers(chunk: RetrievedChunk) -> list[NumberMention]:
    """Numbers in a chunk; a number without its own scale word takes the table's units scale."""
    default = units_scale(chunk.units)
    return [
        m
        if m.scale or not default
        else NumberMention(m.text, m.digits, default, m.percent)
        for m in find_numbers(chunk.text, skip_years=False)
    ]


def match_number(answer: NumberMention, source: NumberMention) -> MatchKind | None:
    """How ``answer`` matches ``source``, or None."""
    if answer.digits == source.digits and (
        answer.scale is None or source.scale is None or answer.scale == source.scale
    ):
        return "literal"
    if answer.scale and source.scale and not (answer.percent or source.percent):
        difference = abs(answer.digits * answer.scale - source.digits * source.scale)
        if difference <= answer.tolerance * answer.scale:
            return "rescaled"
    return None


def _find(
    answer: NumberMention, chunks: dict[str, list[NumberMention]]
) -> tuple[str, MatchKind] | None:
    for alias, numbers in chunks.items():
        for source in numbers:
            if how := match_number(answer, source):
                return alias, how
    return None


def verify(answer: LLMAnswer, context: Context) -> Verification:
    """Check citations (aliases exist) and numbers (backed by a cited chunk)."""
    cited = list(dict.fromkeys(c.strip().upper() for c in answer.citations))
    valid = [a for a in cited if a in context.sources]
    invalid = [a for a in cited if a not in context.sources]

    numbers = {
        alias: _source_numbers(chunk) for alias, chunk in context.sources.items()
    }
    cited_numbers = {a: numbers[a] for a in valid}
    uncited_numbers = {a: n for a, n in numbers.items() if a not in valid}

    checks = []
    for mention in find_numbers(answer.answer):
        if found := _find(mention, cited_numbers):
            checks.append(NumberCheck(mention, matched_in=found[0], how=found[1]))
        else:
            elsewhere = _find(mention, uncited_numbers)
            checks.append(
                NumberCheck(mention, found_uncited=elsewhere[0] if elsewhere else None)
            )
    return Verification(
        valid_citations=valid, invalid_citations=invalid, numbers=checks
    )
