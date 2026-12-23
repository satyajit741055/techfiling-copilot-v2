import json
from datetime import date

from fakes import FakeLLM

from generation_metrics import context_scores, score_case, summarize
from golden import GoldenRecord
from techfiling.generation.generator import generate
from techfiling.retrieval.models import RetrievedChunk

TABLE = "| Line item | 2021 |\n|---|---|\n| iPhone | 191,973 |\n| Mac | 35,190 |"


def chunk(order: int, text: str = TABLE) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"AAPL_10-K_2021_c{order:04d}",
        doc_id="AAPL_10-K_2021",
        ticker="AAPL",
        fiscal_year=2021,
        period_end=date(2021, 9, 25),
        section="Item 7",
        section_title="MD&A",
        type="table",
        breadcrumb="AAPL 10-K 2021 > Item 7",
        text=text,
        element_orders=[order],
        units="dollars in millions",
        score=1.0,
        rank=1,
    )


GOLD = chunk(411)  # labelled grade 3
SUPPORT = chunk(259, "iPhone net sales grew 39% in 2021.")  # labelled grade 2
OTHER = chunk(
    500, "| Line item | 2021 |\n|---|---|\n| Services | 68,425 |"
)  # unlabelled


def item(orders: list[int], relevance: int) -> dict:
    return {
        "match_by": "element_orders",
        "value": orders,
        "relevance": relevance,
        "doc_id": "AAPL_10-K_2021",
        "evidence": "Net sales by category iPhone 191,973",
        "reason": "r",
    }


RECORD = GoldenRecord.model_validate(
    {
        "id": "q001",
        "query": "What were Apple's iPhone net sales in fiscal 2021?",
        "scope_type": "single_doc",
        "doc_id": "AAPL_10-K_2021",
        "category": "exact_numeric",
        "difficulty": "easy",
        "expected_answer": "$191,973 million.",
        "relevant": [item([411], 3), item([259], 2)],
        "expected_values": [
            {
                "label": "iPhone net sales",
                "value": "191,973",
                "scale": "million",
                "unit": "USD",
                "period": "FY2021",
            }
        ],
    }
)


def reply(answer: str, citations: list[str], status: str = "answered") -> str:
    return json.dumps(
        {
            "citations": citations,
            "status": status,
            "calculation": None,
            "answer": answer,
        }
    )


def run(chunks: list[RetrievedChunk], *replies: str):
    return generate(RECORD.query, chunks, llm=FakeLLM(replies))


def test_correct_answer_citing_gold():
    result = run(
        [GOLD, OTHER], reply("iPhone net sales were $191,973 million.", ["S1"])
    )
    score = score_case(RECORD, result, should_answer=True)
    assert score.numeric_correct is True and score.values_missing == []
    assert score.false_refusal is False and score.hallucinated is None
    assert (score.gold_facts_in_context, score.gold_facts_cited) == (1, 1)
    assert score.citation_recall == 1.0 and score.citation_precision == 1.0
    assert score.parse == "first_call"


def test_rescaled_value_counts_as_correct():
    result = run([GOLD], reply("iPhone brought in about $192.0 billion.", ["S1"]))
    assert score_case(RECORD, result, should_answer=True).numeric_correct is True


def test_wrong_value_from_the_same_table_is_not_correct():
    result = run([GOLD], reply("iPhone net sales were $35,190 million.", ["S1"]))
    score = score_case(RECORD, result, should_answer=True)
    assert score.answered  # grounded in S1, so the validator lets it through
    assert score.numeric_correct is False
    assert score.values_missing == ["iPhone net sales"]


def test_citation_recall_counts_only_facts_that_were_in_the_context():
    result = run(
        [GOLD, SUPPORT, OTHER],
        reply("iPhone net sales were $191,973 million.", ["S1", "S3"]),
    )
    score = score_case(RECORD, result, should_answer=True)
    assert (score.gold_facts_in_context, score.gold_facts_cited) == (2, 1)
    assert score.citation_recall == 0.5
    assert score.citation_precision == 0.5  # S3 carries no labelled item


def test_refusal_with_the_answer_present_is_a_false_refusal():
    result = run([GOLD], reply("Not in the sources.", [], "insufficient_context"))
    score = score_case(RECORD, result, should_answer=True)
    assert score.false_refusal is True
    assert score.numeric_correct is False
    assert score.citation_recall is None
    assert score.refusal_reason == "insufficient_context"


def test_no_gold_answer_is_a_hallucination_and_refusal_is_not():
    answered = run([OTHER], reply("Services net sales were $68,425 million.", ["S1"]))
    refused = run([OTHER], reply("Not in the sources.", [], "insufficient_context"))
    a = score_case(RECORD, answered, should_answer=False)
    r = score_case(RECORD, refused, should_answer=False)
    assert a.hallucinated is True and r.hallucinated is False
    assert a.numeric_correct is None and a.false_refusal is None


def test_invalid_alias_and_repaired_parse_are_counted():
    result = run(
        [GOLD],
        "not json",
        reply("iPhone net sales were $191,973 million.", ["S1", "S9"]),
    )
    score = score_case(RECORD, result, should_answer=True)
    assert score.parse == "repaired" and score.llm_calls == 2
    assert (score.cited_aliases, score.invalid_aliases) == (2, 1)


def test_summarize_reports_value_and_n_per_metric():
    good = run([GOLD], reply("iPhone net sales were $191,973 million.", ["S1"]))
    wrong = run([GOLD], reply("iPhone net sales were $35,190 million.", ["S1"]))
    hallucinated = run([OTHER], reply("Services were $68,425 million.", ["S1"]))
    cases = [
        score_case(RECORD, good, should_answer=True),
        score_case(RECORD, wrong, should_answer=True),
        score_case(RECORD, hallucinated, should_answer=False),
    ]
    summary = summarize(cases)
    assert summary["cases"] == 3
    assert summary["numeric_correctness"] == {"value": 0.5, "n": 2}
    assert summary["false_refusal_rate"] == {"value": 0.0, "n": 2}
    assert summary["hallucination_rate"] == {"value": 1.0, "n": 1}
    assert summary["citation_validity"] == {"value": 1.0, "n": 3}
    assert summary["outcomes"] == {"answered": 3}
    assert summary["llm_calls"] == 3


def test_context_scores_on_the_chunks_the_llm_saw():
    # Rank 1 unlabelled, rank 2 the answer, rank 3 the support: hit, MRR 1/2, all facts found.
    scores = context_scores(
        RECORD, [OTHER, GOLD, SUPPORT], k=5, retrieval_latency_ms=12.0
    )
    assert scores["context_hit"] is True
    assert scores["context_rr"] == 0.5
    assert scores["context_recall"] == 1.0
    assert abs(scores["context_precision"] - 2 / 3) < 1e-9
    miss = context_scores(RECORD, [OTHER, SUPPORT], k=5, retrieval_latency_ms=9.0)
    assert (miss["context_hit"], miss["context_recall"]) == (False, 0.5)


def test_context_scores_for_a_negative_are_latency_only():
    negative = RECORD.model_copy(
        update={"scope_type": "negative", "relevant": [], "expected_values": []}
    )
    assert context_scores(negative, [OTHER], k=5, retrieval_latency_ms=7.0) == {
        "retrieval_latency_ms": 7.0
    }


def test_summarize_reports_context_metrics_and_total_latency():
    result = run([GOLD], reply("iPhone net sales were $191,973 million.", ["S1"]))
    score = score_case(RECORD, result, should_answer=True)
    score = score.model_copy(
        update=context_scores(RECORD, result.context, 5, retrieval_latency_ms=100.0)
    )
    summary = summarize([score])
    assert summary["context_hit_rate"] == {"value": 1.0, "n": 1}
    assert summary["retrieval_latency_ms_p50"] == 100.0
    assert summary["total_latency_ms_p50"] == round(100.0 + score.llm_latency_ms, 1)
    isolated = summarize([score_case(RECORD, result, should_answer=True)])
    assert isolated["context_hit_rate"] == {"value": None, "n": 0}
