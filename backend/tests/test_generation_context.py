from datetime import date

import pytest

from techfiling.generation.context import build_context, source_path, table_as_cells
from techfiling.retrieval.models import RetrievedChunk


def chunk(
    n: int, *, doc_id: str = "AAPL_10-K_2024", breadcrumb: str | None = None, **kw
):
    ticker, _, year = doc_id.split("_")
    fields = {
        "chunk_id": f"{doc_id}_c{n:04d}",
        "doc_id": doc_id,
        "ticker": ticker,
        "fiscal_year": int(year),
        "period_end": date(int(year), 9, 28),
        "section": "Item 7",
        "section_title": "MD&A",
        "type": "text",
        "breadcrumb": breadcrumb
        or f"{ticker} 10-K {year} > Part II > Item 7 > MD&A > Topic {n}",
        "text": f"Body of chunk {n}.",
        "element_orders": [n],
        "score": 1.0 / n,
        "rank": n,
    }
    return RetrievedChunk(**{**fields, **kw})


def test_aliases_follow_input_order_and_map_back_to_chunks():
    chunks = [chunk(3), chunk(1), chunk(2)]
    context = build_context(chunks)
    assert list(context.sources) == ["S1", "S2", "S3"]
    assert [c.chunk_id for c in context.sources.values()] == [
        c.chunk_id for c in chunks
    ]
    assert context.text.index('id="S1"') < context.text.index('id="S2"')


def test_single_filing_has_one_header_and_lean_tags():
    text = build_context([chunk(1), chunk(2)]).text
    assert text.startswith(
        "Filing: AAPL 10-K for fiscal year 2024 (period ended 2024-09-28)"
    )
    assert text.count("Filing:") == 1
    assert (
        '<source id="S1">\nSection: Item 7 > MD&A > Topic 1\nBody of chunk 1.\n</source>'
        in text
    )
    for hidden in ("AAPL_10-K_2024_c0001", "score", "element_orders"):
        assert hidden not in text


def test_multi_filing_moves_the_filing_into_each_source():
    text = build_context([chunk(1), chunk(2, doc_id="MSFT_10-K_2023")]).text
    assert not text.startswith("Filing:")
    assert '<source id="S1">\nFiling: AAPL 10-K for fiscal year 2024' in text
    assert '<source id="S2">\nFiling: MSFT 10-K for fiscal year 2023' in text


def test_chunk_text_is_passed_verbatim():
    table = "**Net sales** (dollars in millions)\n\n| Line item | 2024 | 2023 |\n|---|---|---|"
    assert table in build_context([chunk(1, text=table)]).text


@pytest.mark.parametrize(
    ("breadcrumb", "expected"),
    [
        (
            "AAPL 10-K 2024 > Part II > Item 7 > MD&A > Liquidity",
            "Item 7 > MD&A > Liquidity",
        ),
        ("AAPL 10-K 2024 > Item 1 > Business", "Item 1 > Business"),
        ("AAPL 10-K 2024", ""),
    ],
    ids=["with_part", "without_part", "prefix_only"],
)
def test_source_path_drops_filing_prefix_and_part(breadcrumb, expected):
    assert source_path(chunk(1, breadcrumb=breadcrumb)) == expected


def test_empty_chunks_raise():
    with pytest.raises(ValueError, match="at least one chunk"):
        build_context([])


def test_table_as_cells_labels_every_value_and_keeps_other_lines():
    text = (
        "Lease maturities (in millions):\n\n"
        "| Line item | Operating Leases | Finance Leases |\n|---|---|---|\n"
        "| 2025 | 1,066 | 122 |\n| Total minimum lease payments | 6,679 | |"
    )
    assert table_as_cells(text).splitlines() == [
        "Lease maturities (in millions):",
        "",
        "- 2025: Operating Leases: 1,066; Finance Leases: 122",
        "- Total minimum lease payments: Operating Leases: 6,679",
    ]


def test_cells_format_changes_only_the_rendering():
    table = "| Line item | 2021 |\n|---|---|\n| iPhone | 191,973 |"
    markdown = build_context([chunk(1, text=table)])
    cells = build_context([chunk(1, text=table)], table_format="cells")
    assert table in markdown.text and "- iPhone: 2021: 191,973" in cells.text
    assert cells.sources["S1"].text == table  # the validator still sees the stored text
