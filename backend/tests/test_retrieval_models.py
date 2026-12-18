from datetime import date

import pytest
from pydantic import ValidationError

from techfiling.retrieval.models import RetrievedChunk


def payload(**overrides):
    base = {
        "chunk_id": "AAPL_10-K_2021_c0100",
        "doc_id": "AAPL_10-K_2021",
        "ticker": "AAPL",
        "fiscal_year": 2021,
        "period_end": "2021-09-25",
        "section": "Item 7",
        "section_title": "Management's Discussion and Analysis",
        "type": "table",
        "breadcrumb": "AAPL 10-K 2021 > Part II > Item 7",
        "text": "| iPhone | 191,973 |",
        "element_orders": [259],
        "table_id": "AAPL_10-K_2021_t015",
        "headings": ["Products and Services Performance"],
        "table_context": "",
    }
    return {**base, **overrides}


def test_from_payload_attaches_score_rank_and_parses_types():
    chunk = RetrievedChunk.from_payload(payload(), score=0.83, rank=1)
    assert (chunk.score, chunk.rank) == (0.83, 1)
    assert chunk.period_end == date(2021, 9, 25)
    assert chunk.units is None


def test_unlisted_payload_fields_are_ignored():
    chunk = RetrievedChunk.from_payload(payload(), score=0.1, rank=2)
    assert not hasattr(chunk, "headings")


def test_chunk_is_immutable_but_copyable():
    chunk = RetrievedChunk.from_payload(payload(), score=0.1, rank=5)
    with pytest.raises(ValidationError):
        chunk.rank = 1
    assert chunk.model_copy(update={"rank": 1}).rank == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_id": None},
        {"element_orders": []},
        {"type": "image"},
        {"fiscal_year": "twenty"},
    ],
)
def test_bad_payload_fails_fast(overrides):
    with pytest.raises(ValidationError):
        RetrievedChunk.from_payload(payload(**overrides), score=0.1, rank=1)


def test_rank_is_one_based():
    with pytest.raises(ValidationError):
        RetrievedChunk.from_payload(payload(), score=0.1, rank=0)
