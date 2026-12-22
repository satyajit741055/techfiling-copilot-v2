import pytest

from check_golden_labels import (
    Filing,
    check_item,
    check_values,
    contains,
    element_numbers,
    element_words,
    words,
)
from golden import ExpectedValue, GoldenRecord, RelevantItem


def para(order: int, text: str, type_: str = "paragraph") -> dict:
    return {"order": order, "type": type_, "text": text, "table": None}


def table(order: int, markdown: str) -> dict:
    return {
        "order": order,
        "type": "table",
        "text": None,
        "table": {"title": "Obligations", "units": None, "markdown": markdown},
    }


def filing(*elements: dict) -> Filing:
    by_order = {e["order"]: e for e in elements}
    return Filing(
        elements=by_order,
        words={o: element_words(e) for o, e in by_order.items()},
        sha256="x",
    )


def item(orders: list[int], evidence: str, relevance: int = 3) -> RelevantItem:
    return RelevantItem(
        match_by="element_orders",
        value=orders,
        relevance=relevance,
        doc_id="MSFT_10-K_2024",
        evidence=evidence,
        reason="r",
    )


DOC = filing(
    para(1, "Item 7. Management's Discussion", "heading"),
    para(2, "The Company’s net sales grew because of higher iPhone demand."),
    table(
        3,
        "| Line item | 2025 | Total |\n| Purchase commitments (d) | 68,280 | 72,022 |",
    ),
)


def test_words_ignores_punctuation_and_odd_characters() -> None:
    assert (
        words("The Company�s | 1,234")
        == words("the Company’s 1,234")
        == ["the", "company", "s", "1", "234"]
    )


@pytest.mark.parametrize(
    ("needle", "expected"),
    [
        ("net sales grew", True),
        ("grew net sales", False),
        ("net", True),
        ("ne", False),
        ("", False),
    ],
)
def test_contains_needs_whole_words_in_order(needle: str, expected: bool) -> None:
    assert contains(words("The Company's net sales grew"), words(needle)) is expected


def test_valid_paragraph_and_table_items_pass() -> None:
    assert check_item("q1", item([2], "Company's net sales grew because"), DOC).ok
    assert check_item(
        "q1", item([3, 2], "Purchase commitments (d) | 68,280 | 72,022"), DOC
    ).ok


def test_missing_order_is_reported() -> None:
    result = check_item("q1", item([2, 99], "Company's net sales grew because"), DOC)
    assert result.problems == ["orders_missing:[99]"]


def test_changed_row_path_reports_full_overlap_but_not_found() -> None:
    result = check_item(
        "q1", item([3], "Long-term debt > Purchase commitments (d) | 68,280"), DOC
    )
    assert result.problems == ["evidence_not_found"]
    assert result.best_overlap == pytest.approx(5 / 8)
    assert result.remap_candidates == []


def test_moved_order_suggests_remap_candidate() -> None:
    result = check_item(
        "q1", item([3], "net sales grew because of higher iPhone demand"), DOC
    )
    assert result.problems == ["evidence_not_found"]
    assert result.remap_candidates == [2]


def test_grade3_resting_on_heading_only_fails() -> None:
    result = check_item("q1", item([1], "Item 7. Management's Discussion"), DOC)
    assert result.problems == ["grade3_heading_only"]
    assert check_item(
        "q1", item([1], "Item 7. Management's Discussion", relevance=1), DOC
    ).ok


def test_filing_without_parsed_output() -> None:
    assert check_item("q1", item([2], "net sales grew because"), None).problems == [
        "no_parsed_output"
    ]


def parsed_table(
    order: int, units: str | None, rows: list[tuple[str, list[str]]]
) -> dict:
    """A table element as the parser writes it: columns + rows of cells."""
    return {
        "order": order,
        "type": "table",
        "text": None,
        "table": {
            "title": "Net sales",
            "units": units,
            "markdown": "",
            "columns": [{"name": ""}, {"name": "2021"}, {"name": "Change"}],
            "rows": [
                {"label": label, "path": [label], "cells": [{"text": t} for t in cells]}
                for label, cells in rows
            ],
        },
    }


SALES = filing(
    parsed_table(
        10,
        "in millions",
        [("iPhone", ["$191,973", "39 %"]), ("Mac", ["35,190", "23 %"])],
    ),
    para(11, "Apple repurchased 569 million shares for $90.2 billion during 2022."),
)


def value(
    label: str, digits: str, scale: str | None, unit: str = "USD"
) -> ExpectedValue:
    return ExpectedValue(
        label=label, value=digits, scale=scale, unit=unit, period="FY2021"
    )


def record(answer: str, values: list[ExpectedValue], orders: list[int]) -> GoldenRecord:
    return GoldenRecord(
        id="q001",
        query="q",
        scope_type="single_doc",
        doc_id="MSFT_10-K_2024",
        category="exact_numeric",
        difficulty="easy",
        expected_answer=answer,
        relevant=[item(orders, "iPhone 191,973 net sales line")],
        expected_values=values,
    )


def test_element_numbers_reports_row_and_column_with_table_units() -> None:
    numbers = element_numbers(SALES.elements[10])
    mention, where = numbers[0]
    assert where == "row 'iPhone' | col '2021' | cell '$191,973'"
    assert mention.scale == 10**6
    assert numbers[1][0].percent


def test_value_found_in_table_cell_and_answer() -> None:
    rec = record("$191,973 million.", [value("iPhone", "191,973", "million")], [10])
    (result,) = check_values(rec, {"MSFT_10-K_2024": SALES})
    assert result.ok
    assert result.locations == [
        "#10 row 'iPhone' | col '2021' | cell '$191,973' (literal)"
    ]


def test_value_in_prose_matches_at_the_coarser_precision() -> None:
    rec = record(
        "569 million shares for $90.2 billion",
        [value("shares", "569", "million", "shares"), value("cost", "90.2", "billion")],
        [11],
    )
    assert all(r.ok for r in check_values(rec, {"MSFT_10-K_2024": SALES}))


def test_value_missing_from_elements_or_answer_is_reported() -> None:
    rec = record(
        "$195,000 million.",
        [value("iPhone", "195,000", "million"), value("Mac", "35,190", "million")],
        [10],
    )
    wrong, mac = check_values(rec, {"MSFT_10-K_2024": SALES})
    assert wrong.problems == ["value_not_in_cited_elements"]
    assert mac.problems == ["value_not_in_expected_answer"]


def test_percent_never_matches_a_plain_number_or_a_wrong_scale() -> None:
    rec = record(
        "39 and 191,973 thousand",
        [value("growth", "39", None), value("iPhone", "191,973", "thousand")],
        [10],
    )
    growth, unit_slip = check_values(rec, {"MSFT_10-K_2024": SALES})
    assert "value_not_in_cited_elements" in growth.problems
    assert "value_not_in_cited_elements" in unit_slip.problems


def test_grade_1_elements_are_not_searched() -> None:
    rec = record("$191,973 million.", [value("iPhone", "191,973", "million")], [10])
    background = rec.model_copy(
        update={"relevant": [rec.relevant[0].model_copy(update={"relevance": 1})]}
    )
    (result,) = check_values(background, {"MSFT_10-K_2024": SALES})
    assert result.problems == ["value_not_in_cited_elements"]
