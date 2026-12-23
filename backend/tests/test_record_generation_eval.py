from datetime import date

import pytest

from golden import GoldenRecord
from record_generation_eval import build_contexts, eval_records
from techfiling.retrieval.models import RetrievedChunk


def chunk(n: int, orders: list[int], rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"AAPL_10-K_2021_c{n:04d}",
        doc_id="AAPL_10-K_2021",
        ticker="AAPL",
        fiscal_year=2021,
        period_end=date(2021, 9, 25),
        section="Item 7",
        section_title="MD&A",
        type="text",
        breadcrumb="AAPL 10-K 2021 > Item 7",
        text=f"chunk {n}",
        element_orders=orders,
        score=1.0,
        rank=rank,
    )


def item(orders: list[int], relevance: int) -> dict:
    return {
        "match_by": "element_orders",
        "value": orders,
        "relevance": relevance,
        "doc_id": "AAPL_10-K_2021",
        "evidence": "four words of evidence",
        "reason": "r",
    }


def record(relevant: list[dict], **extra) -> GoldenRecord:
    base = {
        "id": "q001",
        "query": "q",
        "scope_type": "single_doc",
        "doc_id": "AAPL_10-K_2021",
        "category": "exact_numeric",
        "difficulty": "easy",
        "expected_answer": "a",
        "relevant": relevant,
    }
    return GoldenRecord.model_validate({**base, **extra})


# Fact A (grade 3) has copies in elements 10 and 20; fact B (grade 2) is element 30; element 40 is grade 1.
REC = record([item([10, 20], 3), item([30], 2), item([40], 1)])
# Pool (ranked): background, copy A@20, four unlabelled, copy A@10. Fact B is not in the pool.
POOL = [
    chunk(4, [40], 1),
    chunk(2, [20], 2),
    chunk(51, [51], 3),
    chunk(52, [52], 4),
    chunk(53, [53], 5),
    chunk(54, [54], 6),
    chunk(1, [10], 7),
]
FILING = [chunk(1, [10], 1), chunk(2, [20], 2), chunk(3, [30], 3), chunk(4, [40], 4)]


def ids(ctx) -> list[str]:
    return [c.chunk_id[-5:] for c in ctx.chunks]


def by_variant(rec: GoldenRecord, k: int = 5) -> dict:
    return {c.variant: c for c in build_contexts(rec, POOL, FILING, k)}


def test_gold_is_one_best_ranked_copy_per_fact_and_out_of_pool_copies_go_last():
    gold = by_variant(REC)["gold"]
    assert ids(gold) == [
        "c0002",
        "c0003",
    ]  # A's best copy (rank 2), then B from the filing
    assert gold.gold_positions == [1, 2]


def test_gold_distractors_keeps_the_top_k_and_swaps_in_a_missing_fact():
    gd = by_variant(REC)["gold_distractors"]
    # top 5 = c0004 (grade 1, kept), c0002 (A), c0051, c0052, c0053; B replaces the last unlabelled.
    assert ids(gd) == ["c0004", "c0002", "c0051", "c0052", "c0003"]
    assert gd.gold_positions == [2, 5]


def test_no_gold_drops_every_labelled_chunk_including_grade_1():
    no_gold = by_variant(REC)["no_gold"]
    assert ids(no_gold) == [
        "c0051",
        "c0052",
        "c0053",
        "c0054",
    ]  # pool has only 4 unlabelled
    assert no_gold.gold_positions == []


def test_negative_records_get_only_no_gold():
    negative = record(
        [],
        scope_type="negative",
        category="negative",
        negative_search_terms=["a", "b", "c", "d"],
    )
    contexts = build_contexts(negative, POOL, FILING, 5)
    assert [c.variant for c in contexts] == ["no_gold"]
    assert len(contexts[0].chunks) == 5


def test_more_gold_chunks_than_k_is_an_error():
    with pytest.raises(ValueError, match="gold chunks > context_k"):
        build_contexts(REC, POOL, FILING, 1)


def test_eval_records_are_single_doc_and_scoped_negatives():
    open_negative = record(
        [],
        scope_type="negative",
        category="negative",
        doc_id=None,
        negative_search_terms=["a", "b", "c", "d"],
    )
    assert eval_records([REC, open_negative]) == [REC]


def test_when_the_top_k_is_all_copies_a_redundant_copy_makes_room():
    rec = record([item([10, 20, 21], 3), item([30], 2)])
    pool = [chunk(1, [10], 1), chunk(2, [20], 2), chunk(5, [21], 3), chunk(6, [60], 4)]
    gd = {c.variant: c for c in build_contexts(rec, pool, FILING, 3)}[
        "gold_distractors"
    ]
    # top 3 are all copies of fact A; the lowest-ranked copy makes room for fact B
    assert ids(gd) == ["c0001", "c0002", "c0003"]


def test_case_ok_rewards_correct_answers_and_correct_refusals():
    from record_generation_eval import case_ok

    def case(should_answer: bool, answered: bool, numeric_correct: bool | None) -> dict:
        return {
            "scores": {
                "should_answer": should_answer,
                "answered": answered,
                "numeric_correct": numeric_correct,
            }
        }

    assert case_ok(case(True, True, None))  # narrative answered
    assert case_ok(case(True, True, True))
    assert not case_ok(case(True, True, False))  # wrong number
    assert not case_ok(case(True, False, None))  # false refusal
    assert case_ok(case(False, False, None))  # correct refusal
    assert not case_ok(case(False, True, None))  # hallucination


def test_diagnose_attributes_pipeline_failures():
    from record_generation_eval import diagnose

    assert diagnose(isolated_ok=True, context_hit=True, pipeline_ok=True) == "works"
    assert diagnose(True, False, False) == "retrieval failure"
    assert diagnose(True, True, False) == "harder real context"
    assert diagnose(False, True, False) == "generation failure"
    assert diagnose(False, False, False) == "generation failure"
    assert diagnose(False, True, True) == "pipeline only"
