from datetime import date

import pytest
from pydantic import ValidationError

from techfiling.generation.models import (
    Answered,
    FilingRef,
    GenerationMeta,
    LLMAnswer,
    Refused,
    Source,
    generation_result_adapter,
)
from techfiling.retrieval.models import RetrievedChunk

CHUNK = RetrievedChunk(
    chunk_id="AAPL_10-K_2024_c0042",
    doc_id="AAPL_10-K_2024",
    ticker="AAPL",
    fiscal_year=2024,
    period_end=date(2024, 9, 28),
    section="Item 8",
    section_title="Financial Statements and Supplementary Data",
    type="table",
    breadcrumb="AAPL 10-K FY2024 > Item 8 > Consolidated Statements of Operations",
    text="Net sales | 391,035 | 383,285 | 394,328",
    element_orders=[512],
    table_id="t012",
    table_title="Consolidated Statements of Operations",
    units="millions",
    score=0.91,
    rank=1,
)
FILING = FilingRef(ticker="AAPL", fiscal_year=2024, period_end=date(2024, 9, 28))
META = GenerationMeta(
    provider="fake", model="fake", prompt_version="v1", context_chunks=1
)
GOOD_LLM_JSON = (
    '{"citations": ["S1"], "status": "answered", "calculation": null, '
    '"answer": "Net sales were $391,035 million."}'
)


def test_llm_answer_parses_valid_json():
    answer = LLMAnswer.model_validate_json(GOOD_LLM_JSON)
    assert answer.citations == ["S1"]
    assert answer.calculation is None


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"citations": ["S1"], "status": "answered", "answer": "x"}',  # calculation missing
        '{"citations": ["S1"], "status": "maybe", "calculation": null, "answer": "x"}',
        '{"citations": "S1", "status": "answered", "calculation": null, "answer": "x"}',
        '{"citations": [], "status": "answered", "calculation": null, "answer": "x", "confidence": 0.9}',
        '{"citations": ["S1"], "status": "answered", "calculation": null}',  # answer missing
    ],
    ids=[
        "missing_calculation",
        "bad_status",
        "citations_not_list",
        "extra_field",
        "missing_answer",
    ],
)
def test_llm_answer_rejects_bad_json(bad_json):
    with pytest.raises(ValidationError):
        LLMAnswer.model_validate_json(bad_json)


def test_llm_answer_coerces_a_bare_number_answer_to_text():
    raw = '{"citations": ["S1"], "status": "answered", "calculation": null, "answer": 191973}'
    assert LLMAnswer.model_validate_json(raw).answer == "191973"


def test_llm_answer_schema_is_strict_compatible():
    schema = LLMAnswer.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(schema["properties"])
    assert list(schema["properties"]) == [
        "citations",
        "status",
        "calculation",
        "answer",
    ]


def test_source_from_chunk_keeps_display_fields_and_drops_internals():
    source = Source.from_chunk("S1", CHUNK)
    assert source.alias == "S1"
    assert source.chunk_id == CHUNK.chunk_id
    assert source.element_orders == [512]
    assert not hasattr(source, "score")


def test_answered_requires_a_source():
    with pytest.raises(ValidationError):
        Answered(question="q", filing=FILING, meta=META, answer="a", sources=[])


def test_refused_requires_a_known_reason():
    with pytest.raises(ValidationError):
        Refused(
            question="q", filing=FILING, meta=META, reason="model_tired", message="m"
        )


@pytest.mark.parametrize(
    "result",
    [
        Answered(
            question="q",
            filing=FILING,
            meta=META,
            answer="a",
            sources=[Source.from_chunk("S1", CHUNK)],
        ),
        Refused(
            question="q", filing=FILING, meta=META, reason="no_context", message="m"
        ),
    ],
    ids=["answered", "refused"],
)
def test_union_round_trips_to_the_right_type(result):
    restored = generation_result_adapter.validate_json(result.model_dump_json())
    assert type(restored) is type(result)
    assert restored == result


def test_union_rejects_unknown_status():
    with pytest.raises(ValidationError):
        generation_result_adapter.validate_python({"status": "partial"})
