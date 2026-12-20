"""Turn retrieved chunks into the numbered sources block the LLM reads.

Each chunk gets a short alias (``S1``..``Sk``) in the order given (best first). The prompt shows
only what the model needs: the filing once in a header, and per source its alias, section path
and text. Everything else (chunk_id, element_orders, ...) is looked up from ``Context.sources``
after the answer comes back. If the chunks come from several filings, the filing moves into each
source instead of the header.
"""

from collections.abc import Sequence
from dataclasses import dataclass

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


def build_context(chunks: Sequence[RetrievedChunk]) -> Context:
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
        lines += [f"Section: {source_path(chunk)}", chunk.text, "</source>"]
        blocks.append("\n".join(lines))
    return Context(text="\n\n".join(blocks), sources=sources)
