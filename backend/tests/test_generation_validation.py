from datetime import date
from decimal import Decimal

import pytest

from techfiling.generation.context import build_context
from techfiling.generation.models import LLMAnswer
from techfiling.generation.validation import (
    NumberMention,
    find_numbers,
    match_number,
    units_scale,
    verify,
)
from techfiling.retrieval.models import RetrievedChunk

TABLE = (
    "The following table shows net sales by category (dollars in millions):\n\n"
    "| Line item | 2021 | Change | 2020 |\n|---|---|---|---|\n"
    "| iPhone (1) | 191,973 | 39% | 137,781 |\n| Services (3) | 68,425 | 27% | 53,768 |\n"
    "| Other income | (1,234) | | 803 |"
)
PROSE = (
    "Total net sales were $365.8 billion in 2021. The Company had 154,000 employees."
)


def chunk(n: int, text: str, units: str | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"AAPL_10-K_2021_c{n:04d}",
        doc_id="AAPL_10-K_2021",
        ticker="AAPL",
        fiscal_year=2021,
        period_end=date(2021, 9, 25),
        section="Item 7",
        section_title="MD&A",
        type="table" if units else "text",
        breadcrumb="AAPL 10-K 2021 > Part II > Item 7 > MD&A",
        text=text,
        element_orders=[n],
        units=units,
        score=1.0,
        rank=n,
    )


CONTEXT = build_context([chunk(1, TABLE, "dollars in millions"), chunk(2, PROSE)])


def answer(text: str, citations: list[str]) -> LLMAnswer:
    return LLMAnswer(
        citations=citations, status="answered", calculation=None, answer=text
    )


# --- extraction ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("iPhone generated $191,973 million in fiscal 2021.", ["191973"]),
        ("Net sales were 53,768 million dollars.", ["53768"]),
        ("Margin was 39% and growth -5.5%.", ["39", "5.5"]),
        ("A loss of $(1,234).", ["1234"]),
        ("About $191.97 billion.", ["191.97"]),
        ("In fiscal 2021 and 2020.", []),
        ("Per the 10-K, Item 7 and Note 4, see S1 (1).", []),
        ("COVID-19 hit Q4 and capacity grew 2.5x.", []),
        ("They sold 2,021 units.", ["2021"]),
        ("As of December 31, 2023, cash was $5 billion.", ["5"]),
        ("Years ended Sept. 24 and June 30; 31 stores.", ["31"]),
        ("Prices may 5 times exceed it.", ["5"]),
    ],
    ids=[
        "currency_scale",
        "scale_after",
        "percent",
        "negative_parens",
        "decimal_billion",
        "years",
        "references_ids_footnote",
        "glued",
        "comma_not_a_year",
        "day_of_month",
        "abbreviated_month_but_not_bare_day",
        "lowercase_may_is_a_verb_number_kept",
    ],
)
def test_find_numbers(text, expected):
    assert [str(m.digits) for m in find_numbers(text)] == expected


def test_find_numbers_reads_scale_words():
    (mention,) = find_numbers("$191.97 billion")
    assert mention.scale == Decimal(10) ** 9
    assert mention.tolerance == Decimal("0.005")


@pytest.mark.parametrize(
    ("units", "scale"),
    [
        ("dollars in millions", 10**6),
        ("shares in thousands", 10**3),
        ("%", None),
        (None, None),
    ],
)
def test_units_scale(units, scale):
    assert units_scale(units) == (Decimal(scale) if scale else None)


# --- matching -----------------------------------------------------------------


def m(text: str, default_scale: int | None = None) -> NumberMention:
    (mention,) = find_numbers(text, skip_years=False)
    if default_scale and mention.scale is None:
        return NumberMention(
            mention.text, mention.digits, Decimal(default_scale), mention.percent
        )
    return mention


@pytest.mark.parametrize(
    ("answer_text", "source_text", "source_scale", "expected"),
    [
        ("$191,973 million", "191,973", 10**6, "literal"),
        (
            "$191,973",
            "191,973",
            10**6,
            "literal",
        ),  # unit left out: still the same figure
        ("39%", "39%", None, "literal"),
        ("a loss of $1,234 million", "(1,234)", 10**6, "literal"),
        ("$191.97 billion", "191,973", 10**6, "rescaled"),
        ("about $192 billion", "191,973", 10**6, "rescaled"),
        ("$191,973 thousand", "191,973", 10**6, None),  # unit slip
        ("$190 billion", "191,973", 10**6, None),
        ("$191.97 billion", "191,973", None, None),  # source scale unknown
        ("41%", "39%", None, None),
    ],
    ids=[
        "literal_with_unit",
        "literal_no_unit",
        "percent",
        "negative",
        "rescaled",
        "rescaled_rounded",
        "unit_slip",
        "wrong_value",
        "unknown_source_scale",
        "wrong_percent",
    ],
)
def test_match_number(answer_text, source_text, source_scale, expected):
    assert match_number(m(answer_text), m(source_text, source_scale)) == expected


# --- verify ---------------------------------------------------------------------


def test_grounded_table_answer():
    result = verify(
        answer("iPhone generated $191,973 million in fiscal 2021.", ["S1"]), CONTEXT
    )
    assert (result.valid_citations, result.invalid_citations) == (["S1"], [])
    (check,) = result.numbers
    assert (check.grounded, check.matched_in, check.how) == (True, "S1", "literal")
    assert result.failures() == []


def test_comparative_year_figure_is_grounded():
    result = verify(
        answer("Services net sales in 2020 were 53,768 million dollars.", ["S1"]),
        CONTEXT,
    )
    assert result.failures() == []


def test_rescaled_table_answer():
    result = verify(answer("iPhone revenue was about $192.0 billion.", ["S1"]), CONTEXT)
    assert result.numbers[0].how == "rescaled"


def test_text_chunk_number_with_its_own_scale():
    result = verify(answer("Net sales were $365.8 billion.", ["S2"]), CONTEXT)
    assert result.numbers[0].how == "literal"


def test_invalid_citations_are_separated_and_normalised():
    result = verify(
        answer("iPhone: $191,973 million.", [" s1", "S9", "S1", "1"]), CONTEXT
    )
    assert result.valid_citations == ["S1"]
    assert result.invalid_citations == ["S9", "1"]
    assert result.failures() == [
        "invalid citation 'S9' (not in the context)",
        "invalid citation '1' (not in the context)",
    ]


def test_no_valid_citation_is_reported():
    assert (
        "no valid citation"
        in verify(answer("Revenue grew.", ["S7"]), CONTEXT).failures()
    )


def test_number_only_in_an_uncited_chunk_is_ungrounded_but_located():
    result = verify(answer("The Company had 154,000 employees.", ["S1"]), CONTEXT)
    (check,) = result.ungrounded
    assert (check.matched_in, check.found_uncited) == (None, "S2")
    assert "found in uncited S2" in result.failures()[0]


def test_made_up_and_derived_numbers_are_ungrounded():
    result = verify(answer("iPhone grew 41% to $191,973 million.", ["S1"]), CONTEXT)
    assert [c.mention.text for c in result.ungrounded] == ["41%"]


def test_text_answer_without_numbers_only_needs_citations():
    result = verify(answer("Retail stores were temporarily closed.", ["S2"]), CONTEXT)
    assert result.numbers == [] and result.failures() == []


def test_number_echoed_from_the_question_is_not_checked():
    a = answer(
        "$191,973 million, of which part is due within the next 12 months.", ["S1"]
    )
    assert verify(a, CONTEXT).ungrounded  # "12" is in no source
    assert not verify(
        a, CONTEXT, "How much is due within the next 12 months?"
    ).ungrounded


def test_number_written_out_in_full_matches_a_scaled_table():
    (check,) = verify(answer("Sales were $191,973,000,000.", ["S1"]), CONTEXT).numbers
    assert check.grounded and check.how == "rescaled"


def calc_answer(calculation: str, text: str) -> LLMAnswer:
    return LLMAnswer(
        citations=["S1"], status="answered", calculation=calculation, answer=text
    )


@pytest.mark.parametrize(
    ("calculation", "text", "grounded"),
    [
        ("191,973 - 137,781 = 54,192", "Growth was $54,192 million.", True),
        ("191,973 - 137,781", "Growth was $54.2 billion.", True),
        ("(191,973 - 68,425) / 68,425", "iPhone was 180.6% larger.", True),
        ("191,973 - 137,781 = 64,192", "Growth was $64,192 million.", False),
        ("191,973 - 99,999", "Growth was $91,974 million.", False),
        ("191,973 - 154,000", "The gap was 37,973.", False),
        ("Subtract last year from this year", "Growth was $54,192 million.", False),
    ],
    ids=[
        "difference",
        "difference_rescaled",
        "growth_rate_percent",
        "model_result_ignored",
        "operand_not_in_context",
        "operand_only_in_uncited_source",
        "words_not_arithmetic",
    ],
)
def test_calculation_backs_a_number_only_when_code_agrees(calculation, text, grounded):
    v = verify(calc_answer(calculation, text), CONTEXT)
    assert (not v.ungrounded) is grounded
