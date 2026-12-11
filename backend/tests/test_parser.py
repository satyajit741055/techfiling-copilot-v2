from bs4 import BeautifulSoup

from techfiling.ingestion.parser.parser import parse_table

META = {"company": "Test Co"}

HEADER = (
    '<tr><td></td><td style="font-weight:bold">2024</td><td style="font-weight:bold">2023</td></tr>'
)


def _row(label: str, style: str, values: tuple[str, str] | None = None) -> str:
    cells = "".join(f"<td>{v}</td>" for v in values) if values else "<td></td><td></td>"
    return f'<tr><td style="{style}">{label}</td>{cells}</tr>'


def _paths(html: str) -> list[str]:
    table = BeautifulSoup(html, "lxml").find("table")
    parsed = parse_table(table, "T_t001", [], META, {}, {})
    return [" > ".join(r.path) for r in parsed.rows if r.row_type == "data"]


def test_hanging_indent_headings_are_siblings() -> None:
    # Apple's equity statement: "Retained earnings:" is drawn at 10pt - 9pt = 1pt, level with
    # "Common stock:", so it must not nest under it (regression: text-indent was ignored).
    html = (
        "<table>"
        + HEADER
        + _row("Common stock:", "padding:2px 1pt")
        + _row("Beginning balances", "padding:2px 1pt 2px 19pt", ("100", "90"))
        + _row("Ending balances", "padding:2px 1pt 2px 19pt", ("110", "100"))
        + _row("Retained earnings:", "padding:2px 1pt 2px 10pt;text-indent:-9pt")
        + _row("Beginning balances", "padding:2px 1pt 2px 19pt", ("50", "40"))
        + _row("Ending balances", "padding:2px 1pt 2px 19pt", ("60", "50"))
        + "</table>"
    )
    assert _paths(html) == [
        "Common stock > Beginning balances",
        "Common stock > Ending balances",
        "Retained earnings > Beginning balances",
        "Retained earnings > Ending balances",
    ]


def test_padding_indent_still_nests() -> None:
    # A heading that really is indented deeper (no negative text-indent) still nests.
    html = (
        "<table>"
        + HEADER
        + _row("Assets:", "padding:2px 1pt")
        + _row("Current assets:", "padding:2px 1pt 2px 10pt")
        + _row("Cash", "padding:2px 1pt 2px 19pt", ("5", "4"))
        + "</table>"
    )
    assert _paths(html) == ["Assets > Current assets > Cash"]
