import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from golden import (
    DEFAULT_GOLDEN,
    GoldenLoadError,
    GoldenRecord,
    load_goldens,
)


def item(doc_id: str, orders: list[int], relevance: int = 3) -> dict[str, Any]:
    return {
        "match_by": "element_orders",
        "value": orders,
        "relevance": relevance,
        "doc_id": doc_id,
        "evidence": "Net sales > Total net sales | 365,817",
        "reason": "Total net sales row, 2021 column.",
    }


SINGLE_DOC: dict[str, Any] = {
    "id": "q001",
    "query": "What were Apple's total net sales in fiscal 2021?",
    "scope_type": "single_doc",
    "doc_id": "AAPL_10-K_2021",
    "category": "exact_numeric",
    "difficulty": "easy",
    "expected_answer": "$365,817 million.",
    "relevant": [item("AAPL_10-K_2021", [350, 259])],
}

GROUPED: dict[str, Any] = {
    **SINGLE_DOC,
    "scope_type": "cross_year",
    "doc_id": None,
    "filters": {"ticker": "AAPL"},
    "group_by": "fiscal_year",
    "groups": [2021, 2025],
    "relevant": [item("AAPL_10-K_2021", [350]), item("AAPL_10-K_2025", [357])],
}

NEGATIVE: dict[str, Any] = {
    **SINGLE_DOC,
    "scope_type": "negative",
    "category": "negative",
    "expected_answer": "Not disclosed in these filings",
    "relevant": [],
    "negative_search_terms": [
        "units sold",
        "unit sales",
        "iPhone units",
        "unit shipments",
    ],
}


IPHONE_VALUE: dict[str, Any] = {
    "label": "iPhone net sales",
    "value": "191,973",
    "scale": "million",
    "unit": "USD",
    "period": "FY2021",
}


def with_(base: dict[str, Any], **changes: Any) -> dict[str, Any]:
    record = copy.deepcopy(base)
    record.update(changes)
    return record


def test_real_golden_file_loads() -> None:
    records = load_goldens(DEFAULT_GOLDEN)
    assert len(records) == 105
    assert len({r.id for r in records}) == 105


@pytest.mark.parametrize(
    "record",
    [
        SINGLE_DOC,
        GROUPED,
        NEGATIVE,
        with_(SINGLE_DOC, expected_values=[IPHONE_VALUE]),
        with_(
            SINGLE_DOC,
            expected_values=[
                {**IPHONE_VALUE, "value": "16.2", "scale": None, "unit": "%"},
                {
                    **IPHONE_VALUE,
                    "value": "2.24",
                    "scale": None,
                    "unit": "USD per share",
                },
            ],
        ),
    ],
    ids=["single", "grouped", "negative", "with-value", "percent-and-per-share"],
)
def test_valid_records_pass(record: dict[str, Any]) -> None:
    GoldenRecord.model_validate_json(json.dumps(record))


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (with_(SINGLE_DOC, colour="red"), "Extra inputs are not permitted"),
        (
            with_(
                GROUPED,
                filters={"ticker": "AAPL", "fiscal_year": "2023"},
                group_by="ticker",
                groups=["AAPL", "MSFT"],
            ),
            "fiscal_year",
        ),
        (
            with_(
                GROUPED,
                groups=None,
                filters={"ticker": "AAPL", "fiscal_year": {"gte": 2025, "lte": 2021}},
                group_by=None,
            ),
            "gte 2025 > lte 2021",
        ),
        (with_(SINGLE_DOC, category="negative"), "both be 'negative'"),
        (with_(NEGATIVE, relevant=[item("AAPL_10-K_2021", [1])]), "no relevant items"),
        (
            with_(NEGATIVE, negative_search_terms=["units sold"]),
            "negative_search_terms",
        ),
        (
            with_(SINGLE_DOC, relevant=[item("AAPL_10-K_2021", [350], relevance=2)]),
            "relevance-3",
        ),
        (
            with_(
                SINGLE_DOC,
                relevant=[
                    item("AAPL_10-K_2021", [350]),
                    item("AAPL_10-K_2021", [350], 2),
                ],
            ),
            "cited in two items",
        ),
        (
            with_(SINGLE_DOC, relevant=[item("MSFT_10-K_2021", [350])]),
            "outside the retrieval scope",
        ),
        (
            with_(GROUPED, filters={"ticker": "MSFT"}, groups=None, group_by=None),
            "outside the retrieval scope",
        ),
        (
            with_(
                GROUPED,
                relevant=[
                    item("AAPL_10-K_2021", [350]),
                    item("AAPL_10-K_2025", [357], 2),
                ],
            ),
            "without relevance-3 evidence: [2025]",
        ),
        (
            with_(GROUPED, filters={"ticker": "AAPL", "fiscal_year": 2021}),
            "must not also be in filters",
        ),
        (with_(GROUPED, groups=["2021", "2025"]), "ints for fiscal_year"),
        (with_(GROUPED, groups=None), "needs group_limit"),
        (with_(NEGATIVE, expected_values=[IPHONE_VALUE]), "no expected_values"),
        (
            with_(SINGLE_DOC, expected_values=[{**IPHONE_VALUE, "value": "$191,973"}]),
            "String should match pattern",
        ),
        (
            with_(SINGLE_DOC, expected_values=[{**IPHONE_VALUE, "value": "191973,0"}]),
            "String should match pattern",
        ),
        (
            with_(SINGLE_DOC, expected_values=[{**IPHONE_VALUE, "unit": "%"}]),
            "a percentage has no scale",
        ),
        (
            with_(SINGLE_DOC, expected_values=[{**IPHONE_VALUE, "unit": "dollars"}]),
            "unit",
        ),
    ],
    ids=[
        "unknown-field",
        "year-as-string",
        "reversed-range",
        "category-scope-mismatch",
        "negative-with-labels",
        "negative-few-terms",
        "no-grade-3",
        "element-cited-twice",
        "single-doc-wrong-filing",
        "filter-excludes-evidence",
        "group-without-grade-3",
        "group-field-in-filters",
        "year-groups-as-strings",
        "discovery-without-limit",
        "negative-with-values",
        "value-with-currency",
        "value-malformed",
        "percent-with-scale",
        "unknown-unit",
    ],
)
def test_invalid_records_fail(record: dict[str, Any], error: str) -> None:
    with pytest.raises(
        ValidationError, match=error.replace("[", r"\[").replace("]", r"\]")
    ):
        GoldenRecord.model_validate_json(json.dumps(record))


def test_answerable_follows_scope_type() -> None:
    assert GoldenRecord.model_validate_json(json.dumps(SINGLE_DOC)).answerable
    assert not GoldenRecord.model_validate_json(json.dumps(NEGATIVE)).answerable


def test_load_reports_every_problem_with_line_numbers(tmp_path: Path) -> None:
    lines = [
        SINGLE_DOC,
        with_(SINGLE_DOC, category="negative"),
        SINGLE_DOC,
        with_(SINGLE_DOC, difficulty="x"),
    ]
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in lines), encoding="utf-8")

    with pytest.raises(GoldenLoadError) as exc:
        load_goldens(path)

    message = str(exc.value)
    assert "line 2:" in message and "line 4:" in message
    assert "duplicate ids: ['q001']" in message
