"""Deterministic checks of an ``LLMAnswer`` against its context: citations and numbers.

This module reports facts only. ``generator.decide`` turns them into ``Answered`` or ``Refused``,
so the policy can change without touching the checks.

Numbers in the answer are matched against the text of the *cited* chunks:
    literal:  same digits, ignoring ``$``, commas and sign (``$191,973 million`` = ``191,973``);
              if both sides have a known scale, the scales must agree (catches thousand/million slips).
    rescaled: value x scale equals source value x source scale, within the rounding of the answer's
              last digit (``$191.97 billion`` = ``191,973`` in a table "in millions"); a number
              written out in full counts as scale 1 (``568,589,000`` = ``568,589`` "in thousands").
    computed: the result of ``calculation``, when it is plain arithmetic (``3,599 - 3,536``) whose
              operands are all in the cited sources. Code does the arithmetic; the model's result is
              never trusted.
Skipped: years (bare 1900-2099), days after a month name (``December 31``), numbers glued to letters
(``10-K``, ``S1``, ``COVID-19``), footnote markers (``(1)``) and numbers echoed from the question
(``within the next 12 months``): the user wrote them, they are not claims from the sources.
"""

import ast
import operator
import re
from dataclasses import dataclass, field
from decimal import Decimal, DivisionByZero, InvalidOperation
from typing import Literal

from techfiling.retrieval.models import RetrievedChunk

from .context import Context
from .models import LLMAnswer

MatchKind = Literal["literal", "rescaled", "computed"]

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
    matched_in: str | None = (
        None  # alias of the cited chunk that backs it ("calculation" if computed)
    )
    how: MatchKind | None = None
    found_uncited: str | None = None  # alias of an uncited chunk that contains it
    source_scale: Decimal | None = None  # scale of the source number it matched

    @property
    def grounded(self) -> bool:
        return self.matched_in is not None


@dataclass(frozen=True)
class Calculation:
    """``calculation`` checked by code: operands located in the cited sources, result computed here.

    ``raw`` is computed on the digits as written; ``absolute`` on digits x scale (None when an
    operand's scale is unknown). ``problem`` says why it can't back a number (None = usable).
    """

    text: str
    operands: list[NumberCheck] = field(default_factory=list)
    raw: Decimal | None = None
    absolute: Decimal | None = None
    problem: str | None = None


@dataclass(frozen=True)
class Verification:
    """Facts about one answer. ``failures()`` renders the problems as short messages."""

    valid_citations: list[str]
    invalid_citations: list[str]
    numbers: list[NumberCheck]
    calculation: Calculation | None = None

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
        calc = self.calculation
        if self.ungrounded and calc and calc.problem:
            messages.append(f"calculation not usable: {calc.problem}")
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


def _mention(match: re.Match[str]) -> NumberMention:
    scale = match["scale"]
    return NumberMention(
        text=match.group(0).strip(),
        digits=Decimal(match["int"].replace(",", "") + (match["frac"] or "")),
        scale=SCALES[scale.lower()] if scale else None,
        percent=bool(match["percent"]),
    )


def find_numbers(text: str, *, skip_years: bool = True) -> list[NumberMention]:
    """Every number in ``text`` worth checking, in order."""
    return [
        _mention(match)
        for match in NUMBER.finditer(text)
        if not (skip_years and _is_skipped(text, match))
    ]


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
    """How ``answer`` matches ``source``, or None. A missing scale counts as 1 when rescaling."""
    if answer.digits == source.digits and (
        answer.scale is None or source.scale is None or answer.scale == source.scale
    ):
        return "literal"
    if (answer.scale or source.scale) and not (answer.percent or source.percent):
        answer_scale, source_scale = answer.scale or 1, source.scale or 1
        difference = abs(answer.digits * answer_scale - source.digits * source_scale)
        if difference <= answer.tolerance * answer_scale:
            return "rescaled"
    return None


Sources = dict[str, list[NumberMention]]


def _find(
    answer: NumberMention, chunks: Sources
) -> tuple[str, MatchKind, NumberMention] | None:
    for alias, numbers in chunks.items():
        for source in numbers:
            if how := match_number(answer, source):
                return alias, how, source
    return None


def _ground(mention: NumberMention, cited: Sources, uncited: Sources) -> NumberCheck:
    """Where ``mention`` is backed: a cited chunk, else (for the record) an uncited one."""
    if found := _find(mention, cited):
        return NumberCheck(
            mention, matched_in=found[0], how=found[1], source_scale=found[2].scale
        )
    elsewhere = _find(mention, uncited)
    return NumberCheck(
        mention,
        found_uncited=elsewhere[0] if elsewhere else None,
        source_scale=elsewhere[2].scale if elsewhere else None,
    )


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ARITHMETIC = re.compile(r"[\sn\d+\-*/().]+")


def _evaluate(node: ast.AST, values: dict[str, Decimal]) -> Decimal:
    """Evaluate a parsed expression of + - * / and named operands; anything else is rejected."""
    match node:
        case ast.Expression(body=body):
            return _evaluate(body, values)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _OPERATORS:
            return _OPERATORS[type(op)](
                _evaluate(left, values), _evaluate(right, values)
            )
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_evaluate(operand, values)
        case ast.Name(id=name) if name in values:
            return values[name]
    raise ValueError("not plain arithmetic")


def check_calculation(text: str, cited: Sources, uncited: Sources) -> Calculation:
    """Parse the left side of ``calculation`` (``3,599 - 3,536 = 63`` -> ``3,599 - 3,536``), locate
    every operand in the cited sources and compute the result. The model's own result is ignored."""
    lhs = text.split("=")[0]
    pieces: list[str] = []
    mentions: list[NumberMention] = []
    last = 0
    for i, match in enumerate(NUMBER.finditer(lhs)):
        prefix = lhs[match.start() : match.start("int")]
        pieces += [
            lhs[last : match.start()],
            "".join(
                ch for ch in prefix if ch in "(-"
            ),  # keep operators the match swallowed
            f"n{i}",
            ")" if match["close"] else "",
        ]
        mentions.append(_mention(match))
        last = match.end()
    pieces.append(lhs[last:])
    expression = "".join(pieces).replace("×", "*").replace("÷", "/")
    expression = re.sub(r"(?<=[\s)\d])x(?=[\s(n])", "*", expression)
    if not mentions or not _ARITHMETIC.fullmatch(expression):
        return Calculation(text, problem="not plain arithmetic")

    operands = [_ground(m, cited, uncited) for m in mentions]
    if missing := [o for o in operands if not o.grounded]:
        where = (
            f"; found in uncited {missing[0].found_uncited}"
            if missing[0].found_uncited
            else ""
        )
        return Calculation(
            text,
            operands,
            problem=f"operand {missing[0].mention.text!r} not in the cited sources{where}",
        )

    def value(o: NumberCheck, scaled: bool) -> Decimal | None:
        if o.mention.percent:
            return o.mention.digits / 100
        if not scaled:
            return o.mention.digits
        scale = o.mention.scale or o.source_scale
        return o.mention.digits * scale if scale else None

    try:
        tree = ast.parse(expression, mode="eval")
        raw = _evaluate(
            tree, {f"n{i}": value(o, False) for i, o in enumerate(operands)}
        )
        scaled = [value(o, True) for o in operands]
        absolute = (
            _evaluate(tree, {f"n{i}": v for i, v in enumerate(scaled)})
            if all(v is not None for v in scaled)
            else None
        )
    except (
        SyntaxError,
        ValueError,
        ZeroDivisionError,
        DivisionByZero,
        InvalidOperation,
    ):
        return Calculation(text, operands, problem="not plain arithmetic")
    return Calculation(text, operands, raw=raw, absolute=absolute)


def matches_result(mention: NumberMention, calc: Calculation) -> bool:
    """``mention`` equals the computed result, within the rounding of its last digit."""
    if calc.raw is None:
        return False
    tolerance = mention.tolerance
    if mention.percent:
        return any(
            abs(mention.digits - abs(v)) <= tolerance
            for v in (calc.raw * 100, calc.raw)
        )
    if abs(mention.digits - abs(calc.raw)) <= tolerance:  # same unit as the operands
        return True
    if calc.absolute is None:
        return False
    scale = mention.scale or 1
    return abs(mention.digits * scale - abs(calc.absolute)) <= tolerance * scale


def verify(answer: LLMAnswer, context: Context, question: str = "") -> Verification:
    """Check citations (aliases exist) and numbers (backed by a cited chunk or by a calculation
    whose operands are in the cited sources). Numbers echoed from ``question`` are not checked."""
    cited = list(dict.fromkeys(c.strip().upper() for c in answer.citations))
    valid = [a for a in cited if a in context.sources]
    invalid = [a for a in cited if a not in context.sources]

    numbers = {
        alias: _source_numbers(chunk) for alias, chunk in context.sources.items()
    }
    cited_numbers = {a: numbers[a] for a in valid}
    uncited_numbers = {a: n for a, n in numbers.items() if a not in valid}
    calc = (
        check_calculation(answer.calculation, cited_numbers, uncited_numbers)
        if answer.calculation
        else None
    )
    echoed = find_numbers(question)

    checks = []
    for mention in find_numbers(answer.answer):
        if any(
            e.digits == mention.digits and e.percent == mention.percent for e in echoed
        ):
            continue
        check = _ground(mention, cited_numbers, uncited_numbers)
        if (
            not check.grounded
            and calc
            and calc.problem is None
            and matches_result(mention, calc)
        ):
            check = NumberCheck(mention, matched_in="calculation", how="computed")
        checks.append(check)
    return Verification(
        valid_citations=valid,
        invalid_citations=invalid,
        numbers=checks,
        calculation=calc,
    )
