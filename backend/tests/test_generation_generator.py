import json
from datetime import date

import pytest
from fakes import FakeLLM

from techfiling.generation.context import build_context
from techfiling.generation.generator import (
    answer_single_filing,
    decide,
    finalize,
    generate,
)
from techfiling.generation.models import (
    Answered,
    FilingRef,
    LLMAnswer,
    Refused,
    generation_result_adapter,
)
from techfiling.generation.prompts import PROMPT_VERSION
from techfiling.model_runtime.types import LLMError
from techfiling.retrieval.models import RetrievalFilter, RetrievedChunk

TABLE = "Net sales (dollars in millions)\n\n| Line item | 2021 | 2020 |\n|---|---|---|\n| iPhone | 191,973 | 137,781 |"


def chunk(
    n: int, text: str = TABLE, units: str | None = "dollars in millions"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"AAPL_10-K_2021_c{n:04d}",
        doc_id="AAPL_10-K_2021",
        ticker="AAPL",
        fiscal_year=2021,
        period_end=date(2021, 9, 25),
        section="Item 7",
        section_title="MD&A",
        type="table" if units else "text",
        breadcrumb="AAPL 10-K 2021 > Part II > Item 7 > MD&A",
        text=text,
        element_orders=[n],
        units=units,
        score=1.0 / n,
        rank=n,
    )


CHUNKS = [chunk(1), chunk(2, "Retail stores were temporarily closed.", None)]


def reply(answer: str, citations: list[str], status: str = "answered") -> str:
    return json.dumps(
        {
            "citations": citations,
            "status": status,
            "calculation": None,
            "answer": answer,
        }
    )


GOOD = reply("iPhone net sales were $191,973 million in fiscal 2021.", ["S1"])


# --- policy -------------------------------------------------------------------


def test_decide_parse_failure_is_invalid_output():
    assert decide(None, None).reason == "invalid_output"


def test_decide_model_refusal_wins_over_citations():
    from techfiling.generation.context import build_context
    from techfiling.generation.validation import verify

    answer = LLMAnswer(
        citations=["S1"], status="insufficient_context", calculation=None, answer="n/a"
    )
    assert (
        decide(answer, verify(answer, build_context(CHUNKS))).reason
        == "insufficient_context"
    )


# --- generate -----------------------------------------------------------------


def test_grounded_answer():
    llm = FakeLLM([GOOD])
    result = generate("iPhone sales?", CHUNKS, llm=llm)
    assert isinstance(result, Answered)
    assert result.answer.startswith("iPhone net sales were $191,973 million")
    assert [(s.alias, s.chunk_id) for s in result.sources] == [
        ("S1", "AAPL_10-K_2021_c0001")
    ]
    assert result.filing == FilingRef(
        ticker="AAPL", fiscal_year=2021, period_end=date(2021, 9, 25)
    )
    assert result.failures == []
    assert (
        result.meta.provider,
        result.meta.llm_calls,
        result.meta.context_chunks,
    ) == ("fake", 1, 2)
    assert result.meta.prompt_version == PROMPT_VERSION


def test_answered_keeps_full_context_and_cited_subset():
    result = generate("iPhone sales?", CHUNKS, llm=FakeLLM([GOOD]))
    assert isinstance(result, Answered)
    assert [s.alias for s in result.context] == ["S1", "S2"]
    assert [s.alias for s in result.sources] == ["S1"]
    assert result.context[1].chunk_id == "AAPL_10-K_2021_c0002"


def test_invalid_citation_is_dropped_and_answer_kept():
    result = generate(
        "iPhone sales?", CHUNKS, llm=FakeLLM([reply("$191,973 million.", ["S1", "S9"])])
    )
    assert isinstance(result, Answered)
    assert [s.alias for s in result.sources] == ["S1"]
    assert result.failures == ["invalid citation 'S9' (not in the context)"]


@pytest.mark.parametrize(
    ("llm_reply", "failure"),
    [
        (
            reply("iPhone net sales were $195,000 million.", ["S1"]),
            "ungrounded number '$195,000 million'",
        ),
        (reply("iPhone net sales were $191,973 million.", ["S9"]), "no valid citation"),
    ],
    ids=["made_up_number", "no_valid_citation"],
)
def test_unverified_answers_are_refused(llm_reply, failure):
    result = generate("iPhone sales?", CHUNKS, llm=FakeLLM([llm_reply]))
    assert isinstance(result, Refused) and result.reason == "unverified"
    assert any(failure in f for f in result.failures)
    assert result.llm_answer is not None  # kept for logs and eval, never shown
    assert "AAPL 10-K for fiscal year 2021 (period ended 2021-09-25)" in result.message
    assert [s.alias for s in result.context] == ["S1", "S2"]


def test_model_says_insufficient_context():
    llm = FakeLLM([reply("No employee count.", ["S1"], status="insufficient_context")])
    result = generate("How many employees?", CHUNKS, llm=llm)
    assert isinstance(result, Refused) and result.reason == "insufficient_context"
    assert "don't answer this question" in result.message


def test_unparseable_twice_is_invalid_output_with_totals():
    llm = FakeLLM(["not json at all", "still not json"])
    result = generate("iPhone sales?", CHUNKS, llm=llm)
    assert isinstance(result, Refused) and result.reason == "invalid_output"
    assert result.llm_answer is None
    assert [f.split(":")[0] for f in result.failures] == ["parse", "parse"]
    assert result.meta.llm_calls == 2
    assert result.meta.completion_tokens == 4 + 3  # word counts of both replies
    assert result.meta.llm_latency_ms == 2.0


def test_repaired_reply_is_answered_and_the_repair_is_recorded():
    result = generate("iPhone sales?", CHUNKS, llm=FakeLLM(["oops", GOOD]))
    assert isinstance(result, Answered)
    assert result.meta.llm_calls == 2
    assert result.failures[0].startswith("parse: invalid_json")


def test_no_chunks_refuses_without_calling_the_llm():
    llm = FakeLLM([])
    filing = FilingRef(ticker="AAPL", fiscal_year=2021)
    result = generate("anything", [], llm=llm, filing=filing)
    assert isinstance(result, Refused) and result.reason == "no_context"
    assert llm.calls == [] and result.meta.llm_calls == 0
    assert result.context == []
    assert (
        result.message
        == "I found no passages in the AAPL 10-K for fiscal year 2021 related to this question."
    )


def test_no_chunks_and_no_filing_is_a_caller_error():
    with pytest.raises(ValueError):
        generate("anything", [], llm=FakeLLM([]))


def test_context_k_limits_what_the_llm_sees():
    llm = FakeLLM([GOOD])
    result = generate("iPhone sales?", CHUNKS, llm=llm, context_k=1)
    assert result.meta.context_chunks == 1
    assert 'id="S2"' not in llm.calls[0].messages[1].content


def test_backend_failure_propagates():
    with pytest.raises(LLMError):
        generate("iPhone sales?", CHUNKS, llm=FakeLLM([LLMError("down")]))


def test_result_round_trips_as_json():
    result = generate("iPhone sales?", CHUNKS, llm=FakeLLM([GOOD]))
    assert generation_result_adapter.validate_json(result.model_dump_json()) == result


# --- answer_single_filing --------------------------------------------------------


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict] = []

    def retrieve(self, query, *, mode, k=10, filters=None):
        self.calls.append({"query": query, "mode": mode, "k": k, "filters": filters})
        return self.chunks[:k]


def test_answer_single_filing_scopes_retrieval_to_one_filing():
    retriever = FakeRetriever(CHUNKS)
    result = answer_single_filing(
        "iPhone sales?",
        "AAPL",
        2021,
        retriever=retriever,
        llm=FakeLLM([GOOD]),
        context_k=3,
    )
    assert isinstance(result, Answered)
    assert retriever.calls == [
        {
            "query": "iPhone sales?",
            "mode": "hybrid_rerank",
            "k": 3,
            "filters": RetrievalFilter(ticker="AAPL", fiscal_year=2021),
        }
    ]


def test_answer_single_filing_with_nothing_retrieved():
    result = answer_single_filing(
        "x", "AAPL", 2031, retriever=FakeRetriever([]), llm=FakeLLM([])
    )
    assert isinstance(result, Refused) and result.reason == "no_context"
    assert result.filing == FilingRef(ticker="AAPL", fiscal_year=2031, period_end=None)


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        reply("It was $999 million.", ["S1"]),
        reply("Not stated.", [], "insufficient_context"),
    ],
    ids=["answered", "unverified", "model_refusal"],
)
def test_finalize_replays_generate_exactly(text):
    result = generate("iPhone sales?", CHUNKS, llm=FakeLLM([text]))
    replayed = finalize(
        result.question,
        result.filing,
        build_context(CHUNKS),
        result.llm_answer,
        meta=result.meta,
    )
    assert replayed == result


def test_number_only_in_an_uncited_chunk_is_refused_not_auto_cited():
    result = generate(
        "iPhone sales?",
        CHUNKS,
        llm=FakeLLM([reply("iPhone net sales were $191,973 million.", ["S2"])]),
    )
    assert isinstance(result, Refused) and result.reason == "unverified"
    assert any("found in uncited S1" in f for f in result.failures)


def test_computed_number_is_accepted_when_code_gets_the_same_result():
    text = json.dumps(
        {
            "citations": ["S1"],
            "status": "answered",
            "calculation": "191,973 - 137,781 = 54,192",
            "answer": "iPhone net sales grew by $54,192 million.",
        }
    )
    result = generate("iPhone growth?", CHUNKS, llm=FakeLLM([text]))
    assert isinstance(result, Answered)


def test_wrong_arithmetic_is_refused():
    text = json.dumps(
        {
            "citations": ["S1"],
            "status": "answered",
            "calculation": "191,973 - 137,781 = 64,192",
            "answer": "iPhone net sales grew by $64,192 million.",
        }
    )
    result = generate("iPhone growth?", CHUNKS, llm=FakeLLM([text]))
    assert isinstance(result, Refused) and result.reason == "unverified"
