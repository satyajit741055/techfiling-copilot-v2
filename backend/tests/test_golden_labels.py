import pytest

from check_golden_labels import Filing, check_item, contains, element_words, words
from golden import RelevantItem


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
