"""Golden dataset schema: the shape and the internal rules of one golden record.

This validates each record on its own (types, allowed values, scope and grouping rules), using only
what is inside the record. Whether a label still points at the right parsed element is a separate
check against ``data/parsed/`` (the label checker).

Usage (from backend/):
    uv run python eval/scripts/golden.py            # load the default file, print a summary
    uv run python eval/scripts/golden.py <path>

Other eval scripts in this folder import it directly: ``from golden import GoldenRecord, load_goldens``.
"""

from __future__ import annotations

import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from techfiling.generation.validation import (
    SCALES,
    MatchKind,
    NumberMention,
    match_number,
)

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"
DEFAULT_GOLDEN = GOLDEN_DIR / "golden.jsonl"

ScopeType = Literal[
    "single_doc",
    "open_corpus",
    "cross_year",
    "cross_company",
    "cross_company_year",
    "negative",
]
Category = Literal[
    "exact_numeric",
    "trend_explanation",
    "risk_factor",
    "accounting_policy",
    "business_description",
    "cross_section",
    "table_structure",
    "negative",
]
Difficulty = Literal["easy", "medium", "hard"]
GroupBy = Literal["ticker", "fiscal_year", "doc_id"]
ScaleWord = Literal["thousand", "million", "billion"]
ValueUnit = Literal["USD", "USD per share", "RMB", "%", "shares", "count"]

DocId = Annotated[str, StringConstraints(pattern=r"^[A-Z]+_10-K_\d{4}$")]
Ticker = Annotated[str, StringConstraints(pattern=r"^[A-Z]+$")]
FiscalYear = Annotated[int, Field(ge=2000, le=2100)]

SINGLE_FILING: set[str] = {"single_doc", "open_corpus"}
MAX_GROUPS = 6
MIN_NEGATIVE_TERMS = 4
MIN_EVIDENCE_WORDS = 4
# Digits as printed in the filing: "191,973", "16.2", "2.24". No sign, currency or scale word.
NUMBER_TEXT = r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$"


def ticker_of(doc_id: str) -> str:
    return doc_id.split("_", 1)[0]


def year_of(doc_id: str) -> int:
    return int(doc_id.rsplit("_", 1)[1])


def group_key(doc_id: str, group_by: str) -> str | int:
    """The group a filing falls into: its ticker, its fiscal year or the doc_id itself."""
    return {"ticker": ticker_of, "fiscal_year": year_of, "doc_id": str}[group_by](
        doc_id
    )


class _Strict(BaseModel):
    # strict: "2023" is not accepted as 2023. extra="forbid": a misspelled field name is an error.
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class YearRange(_Strict):
    gte: FiscalYear
    lte: FiscalYear

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.gte > self.lte:
            raise ValueError(f"range gte {self.gte} > lte {self.lte}")
        return self


def _matches(value: str | int, spec: str | int | list | YearRange | None) -> bool:
    if spec is None:
        return True
    if isinstance(spec, YearRange):
        return spec.gte <= value <= spec.lte
    if isinstance(spec, list):
        return value in spec
    return value == spec


class Filters(_Strict):
    """Retrieval scope as payload filters. A value is a single value, a list (any of) or a range."""

    ticker: Ticker | list[Ticker] | None = None
    fiscal_year: FiscalYear | list[FiscalYear] | YearRange | None = None
    doc_id: DocId | list[DocId] | None = None
    form: Literal["10-K"] | None = None

    def matches(self, doc_id: str) -> bool:
        return (
            _matches(ticker_of(doc_id), self.ticker)
            and _matches(year_of(doc_id), self.fiscal_year)
            and _matches(doc_id, self.doc_id)
        )


class RelevantItem(_Strict):
    """One fact in one filing. ``value`` lists every element in that filing that states it."""

    match_by: Literal["element_orders"]
    value: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    relevance: Literal[1, 2, 3]
    doc_id: DocId
    evidence: str
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(set(self.value)) != len(self.value):
            raise ValueError(f"duplicate orders in value {self.value}")
        if len(self.evidence.split()) < MIN_EVIDENCE_WORDS:
            raise ValueError(
                f"evidence needs >= {MIN_EVIDENCE_WORDS} words: {self.evidence!r}"
            )
        return self


class ExpectedValue(_Strict):
    """One number a correct answer must contain, copied from a cited element.

    ``value`` is the digits as printed (absolute: a loss of ``(1,362)`` is ``"1,362"``, the label says
    "loss"). ``scale`` is the word the source uses or its table units imply (``None`` if neither).
    """

    label: str = Field(min_length=1)
    value: Annotated[str, StringConstraints(pattern=NUMBER_TEXT)]
    scale: ScaleWord | None
    unit: ValueUnit
    period: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.unit == "%" and self.scale is not None:
            raise ValueError("a percentage has no scale")
        return self


def expected_mention(value: ExpectedValue) -> NumberMention:
    return NumberMention(
        text=value.value,
        digits=Decimal(value.value.replace(",", "")),
        scale=SCALES[value.scale] if value.scale else None,
        percent=value.unit == "%",
    )


def same_value(a: NumberMention, b: NumberMention) -> MatchKind | None:
    """Equal numbers, at the precision of the less precise one ("$18.8 billion" = 18,761 million)."""
    if a.percent != b.percent:
        return None
    return match_number(a, b) or match_number(b, a)


class GoldenRecord(_Strict):
    id: Annotated[str, StringConstraints(pattern=r"^q\d{3}$")]
    query: str = Field(min_length=1)
    scope_type: ScopeType
    doc_id: DocId | None
    category: Category
    difficulty: Difficulty
    expected_answer: str = Field(min_length=1)
    relevant: list[RelevantItem]
    expected_values: list[ExpectedValue] = Field(default_factory=list)
    filters: Filters | None = None
    group_by: GroupBy | None = None
    groups: list[int] | list[str] | None = None
    group_limit: PositiveInt | None = None
    negative_search_terms: list[str] | None = None
    notes: str | None = None

    @property
    def is_negative(self) -> bool:
        return self.scope_type == "negative"

    @property
    def answerable(self) -> bool:
        """The answer is in the filings (every non-negative record)."""
        return not self.is_negative

    @property
    def doc_ids(self) -> set[str]:
        """Filings the labels come from."""
        return {item.doc_id for item in self.relevant}

    def in_scope(self, doc_id: str) -> bool:
        """Could the retriever, given this record's scope, ever return a chunk from ``doc_id``?"""
        if self.doc_id is not None:
            return doc_id == self.doc_id
        if self.filters is not None and not self.filters.matches(doc_id):
            return False
        if self.group_by is not None and self.groups is not None:
            return group_key(doc_id, self.group_by) in self.groups
        return True

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.is_negative != (self.category == "negative"):
            raise ValueError(
                "scope_type and category must both be 'negative', or neither"
            )
        # Grouping config first: in_scope() relies on it, so a malformed group would otherwise
        # surface as a misleading "outside the retrieval scope" error.
        self._check_grouping()
        if self.is_negative:
            self._check_negative()
        else:
            self._check_positive()
        return self

    def _check_negative(self) -> None:
        if self.relevant:
            raise ValueError("negative record must have no relevant items")
        if self.expected_values:
            raise ValueError("negative record must have no expected_values")
        if len(self.negative_search_terms or []) < MIN_NEGATIVE_TERMS:
            raise ValueError(
                f"negative record needs >= {MIN_NEGATIVE_TERMS} negative_search_terms"
            )
        if self.filters is not None or self.group_by is not None:
            raise ValueError("negative record is scoped by doc_id only (or open)")

    def _check_positive(self) -> None:
        if self.negative_search_terms is not None:
            raise ValueError("negative_search_terms is only for negative records")
        if not any(item.relevance == 3 for item in self.relevant):
            raise ValueError("needs at least one relevance-3 item")

        seen: set[tuple[str, int]] = set()
        for item in self.relevant:
            for order in item.value:
                if (item.doc_id, order) in seen:
                    raise ValueError(f"{item.doc_id}#{order} is cited in two items")
                seen.add((item.doc_id, order))

        if self.scope_type in SINGLE_FILING:
            if self.filters is not None or self.group_by is not None:
                raise ValueError(f"{self.scope_type} takes no filters or group_by")
            if self.scope_type == "single_doc" and self.doc_id is None:
                raise ValueError("single_doc needs doc_id")
            if self.scope_type == "open_corpus" and self.doc_id is not None:
                raise ValueError("open_corpus must have doc_id null")
            if len(self.doc_ids) != 1:
                raise ValueError(
                    f"{self.scope_type} evidence must come from one filing"
                )
        else:
            if self.doc_id is not None:
                raise ValueError(
                    f"{self.scope_type} must have doc_id null (scope via filters/groups)"
                )
            if self.filters is None and self.group_by is None:
                raise ValueError(f"{self.scope_type} needs filters and/or group_by")
            if len(self.doc_ids) < 2:
                raise ValueError(f"{self.scope_type} needs evidence from >= 2 filings")

        out_of_scope = sorted(d for d in self.doc_ids if not self.in_scope(d))
        if out_of_scope:
            raise ValueError(
                f"evidence from filings outside the retrieval scope: {out_of_scope}"
            )

    def _check_grouping(self) -> None:
        if self.group_by is None:
            if self.groups is not None or self.group_limit is not None:
                raise ValueError("groups / group_limit need group_by")
            return
        if (
            self.filters is not None
            and getattr(self.filters, self.group_by) is not None
        ):
            raise ValueError(
                f"group_by field {self.group_by!r} must not also be in filters"
            )
        if self.groups is None:
            if self.group_limit is None:
                raise ValueError(
                    "discovery mode (group_by without groups) needs group_limit"
                )
            return
        if self.group_limit is not None:
            raise ValueError("group_limit is only for discovery mode (no groups)")
        if not 2 <= len(self.groups) <= MAX_GROUPS or len(set(self.groups)) != len(
            self.groups
        ):
            raise ValueError(
                f"groups must hold 2-{MAX_GROUPS} unique values: {self.groups}"
            )
        if (self.group_by == "fiscal_year") != all(
            isinstance(g, int) for g in self.groups
        ):
            raise ValueError("groups are ints for fiscal_year, strings otherwise")
        # A grouped query is a hit only if every group gets a hit, so every group needs grade 3.
        covered = {
            group_key(i.doc_id, self.group_by)
            for i in self.relevant
            if i.relevance == 3
        }
        missing = [g for g in self.groups if g not in covered]
        if missing:
            raise ValueError(f"groups without relevance-3 evidence: {missing}")


class GoldenLoadError(ValueError):
    """One or more golden records are invalid. The message lists every problem, not just the first."""


def load_goldens(path: Path = DEFAULT_GOLDEN) -> list[GoldenRecord]:
    records: list[GoldenRecord] = []
    errors: list[str] = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            records.append(GoldenRecord.model_validate_json(line))
        except ValidationError as exc:
            errors.append(f"line {line_no}: {exc}")

    dupes = [i for i, n in Counter(r.id for r in records).items() if n > 1]
    if dupes:
        errors.append(f"duplicate ids: {dupes}")
    if errors:
        raise GoldenLoadError(
            f"{path.name}: {len(errors)} problem(s)\n" + "\n".join(errors)
        )
    return records


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_GOLDEN
    try:
        records = load_goldens(path)
    except GoldenLoadError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{path.name}: {len(records)} records OK")
    for field in ("scope_type", "category", "difficulty"):
        counts = Counter(getattr(r, field) for r in records)
        print(f"  {field}: " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))
    print(f"  relevant items: {sum(len(r.relevant) for r in records)}")
    with_values = [r for r in records if r.expected_values]
    print(
        f"  expected_values: {sum(len(r.expected_values) for r in with_values)}"
        f" in {len(with_values)} records"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
