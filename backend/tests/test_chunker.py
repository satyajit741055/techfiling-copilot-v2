import json
from pathlib import Path
from typing import Any

import pytest

from techfiling.ingestion.chunker.chunker import (
    chunk_doc_id,
    chunk_document,
    list_doc_ids,
    load_document_metadata,
    merge_tiny,
    split_long,
    split_table_markdown,
)

DOC_ID = "TEST_10-K_2021"
REAL_PARSED = Path(__file__).resolve().parents[2] / "data" / "parsed"


def el(
    order: int,
    type_: str,
    text: str | None = None,
    section: str = "Item 1",
    table: dict | None = None,
) -> dict[str, Any]:
    return {
        "doc_id": DOC_ID,
        "order": order,
        "type": type_,
        "part": "Part I" if section in ("Item 1", "Item 1A") else "Part II",
        "section": section,
        "section_title": {"Item 1": "Business", "Item 1A": "Risk Factors"}.get(
            section, "Other"
        ),
        "text": text,
        "table": table,
    }


def para(order: int, text: str, section: str = "Item 1") -> dict[str, Any]:
    return el(order, "paragraph", text, section)


def heading(order: int, text: str, section: str = "Item 1") -> dict[str, Any]:
    return el(order, "heading", text, section)


SENTENCE = "The Company designs and sells smartphones, computers and services worldwide."  # 77 chars


def table_md(n_rows: int) -> str:
    rows = "\n".join(
        f"| Net sales > Product {i} | {i},000 | {i},500 |" for i in range(n_rows)
    )
    return f"**Net sales by category** (In millions)\n\n| Line item | 2021 | 2020 |\n|---|---|---|\n{rows}"


def table_el(
    order: int,
    n_rows: int,
    intro: str | None = "The following table shows net sales by category.",
) -> dict[str, Any]:
    return el(
        order,
        "table",
        table={
            "table_id": f"{DOC_ID}_t001",
            "title": "Net sales by category",
            "units": "In millions",
            "intro": intro,
            "markdown": table_md(n_rows),
        },
    )


def orders(chunks: list[dict]) -> list[list[int]]:
    return [c["element_orders"] for c in chunks]


# --- boundaries -------------------------------------------------------------------------


def test_chunks_never_cross_a_section_boundary() -> None:
    chunks = chunk_document(
        [para(1, SENTENCE), para(2, SENTENCE, "Item 1A"), para(3, SENTENCE, "Item 1A")]
    )
    assert orders(chunks) == [[1], [2, 3]]
    assert [c["section"] for c in chunks] == ["Item 1", "Item 1A"]


def test_small_paragraphs_are_packed_until_the_budget() -> None:
    els = [para(i, SENTENCE) for i in range(1, 6)]  # 5 x 77 chars
    chunks = chunk_document(els, max_chars=200)
    assert orders(chunks) == [[1, 2], [3, 4], [5]]
    assert all(len(c["text"]) <= 200 for c in chunks)


def test_long_paragraph_is_split_at_sentences_without_losing_text() -> None:
    text = " ".join([SENTENCE] * 6)
    pieces = split_long(text, max_chars=200)
    assert len(pieces) == 3
    assert all(len(p) <= 200 for p in pieces)
    assert " ".join(pieces) == text


def test_single_sentence_longer_than_budget_stays_whole() -> None:
    assert split_long(SENTENCE, max_chars=20) == [SENTENCE]


# --- headings and breadcrumbs -----------------------------------------------------------


def test_heading_after_body_starts_a_new_chunk_and_goes_into_the_breadcrumb() -> None:
    chunks = chunk_document(
        [para(1, SENTENCE), heading(2, "Competition"), para(3, SENTENCE)]
    )
    assert orders(chunks) == [[1], [3]]
    assert chunks[1]["headings"] == ["Competition"]
    assert (
        chunks[1]["breadcrumb"]
        == "TEST 10-K 2021 > Part I > Item 1 > Business > Competition"
    )
    assert "Competition" not in chunks[1]["text"]
    assert chunks[1]["embed_text"] == f"{chunks[1]['breadcrumb']}\n\n{SENTENCE}"


def test_sibling_risk_titles_replace_each_other_instead_of_nesting() -> None:
    els = [
        heading(1, "Financial Risks", "Item 1A"),
        heading(2, "The Company may face losses from currency movements.", "Item 1A"),
        para(3, SENTENCE, "Item 1A"),
        heading(
            4, "The Company may face higher interest costs on its debt.", "Item 1A"
        ),
        para(5, SENTENCE, "Item 1A"),
        heading(6, "Legal Risks", "Item 1A"),
        para(7, SENTENCE, "Item 1A"),
    ]
    chunks = chunk_document(els)
    assert [c["headings"] for c in chunks] == [
        ["Financial Risks", "The Company may face losses from currency movements."],
        ["Financial Risks", "The Company may face higher interest costs on its debt."],
        ["Legal Risks"],  # a new category after a closed title starts a fresh path
    ]


def test_heading_path_resets_at_a_new_section() -> None:
    chunks = chunk_document(
        [heading(1, "Competition"), para(2, SENTENCE), para(3, SENTENCE, "Item 1A")]
    )
    assert [c["headings"] for c in chunks] == [["Competition"], []]


@pytest.mark.parametrize(
    ("pseudo", "expected"), [(True, [[1, 2, 3], [4, 5]]), (False, [[1, 2, 3, 4, 5]])]
)
def test_short_subheading_paragraph_starts_a_new_chunk(
    pseudo: bool, expected: list[list[int]]
) -> None:
    els = [
        para(1, SENTENCE),
        para(2, SENTENCE),
        para(3, SENTENCE),
        para(4, "Greater China"),
        para(5, SENTENCE),
    ]
    chunks = chunk_document(els, max_chars=1200, pseudo_headings=pseudo)
    assert orders(chunks) == expected
    if pseudo:
        assert chunks[1]["text"].startswith("Greater China\n\n")


# --- tables -----------------------------------------------------------------------------


def test_table_is_its_own_chunk_with_its_intro() -> None:
    chunks = chunk_document(
        [para(1, SENTENCE), table_el(2, n_rows=3), para(3, SENTENCE)]
    )
    assert [c["type"] for c in chunks] == ["text", "table", "text"]
    assert orders(chunks) == [[1], [2], [3]]
    table = chunks[1]
    assert table["text"].startswith(
        "The following table shows net sales by category.\n\n**Net sales by category**"
    )
    assert table["table_id"] == f"{DOC_ID}_t001"
    assert table["units"] == "In millions"


def test_small_table_is_not_split() -> None:
    md = table_md(3)
    assert split_table_markdown(md, max_chars=10_000) == [md]


def test_big_table_is_split_by_rows_repeating_title_units_and_header() -> None:
    md = table_md(30)
    pieces = split_table_markdown(md, max_chars=400)
    head = md.split("\n")[:4]  # title + units line, blank, header row, separator
    body_rows = md.split("\n")[4:]

    assert len(pieces) > 1
    assert all(p.split("\n")[:4] == head for p in pieces)
    assert [
        r for p in pieces for r in p.split("\n")[4:]
    ] == body_rows  # every row once, in order
    assert all(len(p) <= 400 for p in pieces)


def test_every_piece_of_a_split_table_points_at_the_same_element() -> None:
    chunks = chunk_document([table_el(7, n_rows=30)], table_max_chars=400)
    assert len(chunks) > 1
    assert all(c["type"] == "table" and c["element_orders"] == [7] for c in chunks)


# --- merge_tiny -------------------------------------------------------------------------


def chunk(
    text: str, orders_: list[int], section: str = "Item 1", type_: str = "text"
) -> dict[str, Any]:
    return {
        "chunk_id": "x",
        "doc_id": DOC_ID,
        "section": section,
        "type": type_,
        "text": text,
        "element_orders": orders_,
        "breadcrumb": "B",
    }


def test_tiny_chunk_is_merged_into_the_next_and_ids_are_renumbered() -> None:
    out = merge_tiny(
        [chunk("Tiny.", [1]), chunk(SENTENCE, [2]), chunk(SENTENCE, [3])],
        min_chars=50,
        max_chars=1200,
    )
    assert orders(out) == [[1, 2], [3]]
    assert out[0]["text"] == f"Tiny.\n\n{SENTENCE}"
    assert out[0]["embed_text"] == f"B\n\nTiny.\n\n{SENTENCE}"
    assert [c["chunk_id"] for c in out] == [f"{DOC_ID}_c0000", f"{DOC_ID}_c0001"]


@pytest.mark.parametrize(
    "nxt",
    [chunk(SENTENCE, [2], section="Item 1A"), chunk(SENTENCE, [2], type_="table")],
    ids=["other-section", "table"],
)
def test_tiny_chunk_is_not_merged_across_sections_or_into_tables(
    nxt: dict[str, Any],
) -> None:
    assert orders(merge_tiny([chunk("Tiny.", [1]), nxt], min_chars=50)) == [[1], [2]]


# --- file loading and metadata ----------------------------------------------------------


def write_doc(tmp_path: Path, metadata: dict[str, Any], elements: list[dict]) -> Path:
    (tmp_path / f"{DOC_ID}.document.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    (tmp_path / f"{DOC_ID}.elements.jsonl").write_text(
        "\n".join(map(json.dumps, elements)) + "\n", encoding="utf-8"
    )
    return tmp_path


META = {
    "doc_id": DOC_ID,
    "ticker": "TEST",
    "fiscal_year": 2021,
    "form": "10-K",
    "period_end": "2021-09-25",
}


def test_chunk_doc_id_stamps_filing_metadata_on_every_chunk(tmp_path: Path) -> None:
    parsed = write_doc(tmp_path, META, [para(1, SENTENCE), table_el(2, n_rows=3)])
    chunks = chunk_doc_id(DOC_ID, parsed)
    assert list_doc_ids(parsed) == [DOC_ID]
    assert all(
        (c["ticker"], c["fiscal_year"], c["form"], c["period_end"])
        == ("TEST", 2021, "10-K", "2021-09-25")
        for c in chunks
    )


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({**META, "doc_id": "OTHER_10-K_2021"}, "doc_id mismatch"),
        ({**META, "period_end": None}, "period_end"),
    ],
    ids=["wrong-doc-id", "missing-field"],
)
def test_bad_metadata_fails_loudly(
    tmp_path: Path, metadata: dict[str, Any], error: str
) -> None:
    parsed = write_doc(tmp_path, metadata, [para(1, SENTENCE)])
    with pytest.raises(ValueError, match=error):
        load_document_metadata(DOC_ID, parsed)


# --- real corpus (skipped when data/parsed is absent) -----------------------------------


@pytest.mark.skipif(not REAL_PARSED.exists(), reason="needs data/parsed")
def test_no_content_element_is_lost_on_the_real_corpus() -> None:
    for doc_id in list_doc_ids(REAL_PARSED):
        elements = [
            json.loads(line)
            for line in (REAL_PARSED / f"{doc_id}.elements.jsonl").open(
                encoding="utf-8"
            )
        ]
        content = {
            e["order"]
            for e in elements
            if e["type"] == "table"
            or (e["type"] == "paragraph" and (e["text"] or "").strip())
        }
        covered = {
            o for c in chunk_doc_id(doc_id, REAL_PARSED) for o in c["element_orders"]
        }
        assert content <= covered, (
            f"{doc_id}: lost orders {sorted(content - covered)[:10]}"
        )
