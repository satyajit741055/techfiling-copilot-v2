"""Turn retrieved chunks into the numbered sources block the LLM reads.

Each chunk gets a short alias (``S1``..``Sk``) in the order given (best first). The prompt shows
only what the model needs: the filing once in a header, and per source its alias, section path
and text. Everything else (chunk_id, element_orders, ...) is looked up from ``Context.sources``
after the answer comes back. If the chunks come from several filings, the filing moves into each
source instead of the header.

Table format: ``markdown`` shows tables as stored; ``cells`` rewrites every table row as
``- <row label>: <column>: <value>; ...``, so each value carries its row and column labels (small
models misread rows and columns of wide markdown tables). Only the rendering changes: the validator
still checks numbers against the stored chunk text.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from techfiling.retrieval.models import RetrievedChunk


@dataclass(frozen=True)
class Context:
    """The rendered sources block and the alias map back to the chunks."""

    text: str
    sources: dict[str, RetrievedChunk]  # alias -> chunk, in prompt order


def filing_label(chunk: RetrievedChunk) -> str:
    """E.g. ``AAPL 10-K for fiscal year 2024 (period ended 2024-09-28)``."""
    return (
        f"{chunk.ticker} 10-K for fiscal year {chunk.fiscal_year} "
        f"(period ended {chunk.period_end.isoformat()})"
    )


def source_path(chunk: RetrievedChunk) -> str:
    """Breadcrumb without the filing prefix and the Part, e.g. ``Item 7 > MD&A > Liquidity``."""
    parts = chunk.breadcrumb.split(" > ")[1:]
    if parts and parts[0].startswith("Part "):
        parts = parts[1:]
    return " > ".join(parts)


TableFormat = Literal["markdown", "cells"]


def table_as_cells(text: str) -> str:
    """Rewrite markdown tables in ``text`` as one line per row with labelled values; other lines stay."""
    out: list[str] = []
    header: list[str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not (
            len(stripped) > 1 and stripped.startswith("|") and stripped.endswith("|")
        ):
            header = None
            out.append(line)
            continue
        cells = [c.strip() for c in stripped[1:-1].split("|")]
        if header is None:
            header = cells
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue  # the |---| separator
        pairs = [f"{h}: {v}" for h, v in zip(header[1:], cells[1:], strict=False) if v]
        out.append(f"- {cells[0]}: " + "; ".join(pairs) if pairs else f"- {cells[0]}")
    return "\n".join(out)


def build_context(
    chunks: Sequence[RetrievedChunk], table_format: TableFormat = "markdown"
) -> Context:
    """Render ``chunks`` as tagged sources ``S1``..``Sk``.

    Raises:
        ValueError: If ``chunks`` is empty (the caller refuses with ``no_context`` before this).
    """
    if not chunks:
        raise ValueError("build_context needs at least one chunk")
    sources = {f"S{i}": chunk for i, chunk in enumerate(chunks, start=1)}
    single_filing = len({chunk.doc_id for chunk in chunks}) == 1

    blocks = [f"Filing: {filing_label(chunks[0])}"] if single_filing else []
    for alias, chunk in sources.items():
        lines = [f'<source id="{alias}">']
        if not single_filing:
            lines.append(f"Filing: {filing_label(chunk)}")
        text = table_as_cells(chunk.text) if table_format == "cells" else chunk.text
        lines += [f"Section: {source_path(chunk)}", text, "</source>"]
        blocks.append("\n".join(lines))
    return Context(text="\n\n".join(blocks), sources=sources)
