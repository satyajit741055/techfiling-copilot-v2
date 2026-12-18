import math
from types import SimpleNamespace
from typing import Any

import pytest

from golden import GoldenRecord
from retrieval_metrics import score_list, score_record

DOC = "AAPL_10-K_2021"


def item(orders: list[int], relevance: int = 3, doc_id: str = DOC) -> dict[str, Any]:
    return {
        "match_by": "element_orders",
        "value": orders,
        "relevance": relevance,
        "doc_id": doc_id,
        "evidence": "four words of evidence",
        "reason": "test",
    }


def record(relevant: list[dict], **overrides) -> GoldenRecord:
    base = {
        "id": "q001",
        "query": "q",
        "scope_type": "single_doc",
        "doc_id": DOC,
        "category": "exact_numeric",
        "difficulty": "easy",
        "expected_answer": "a",
        "relevant": relevant,
    }
    return GoldenRecord.model_validate({**base, **overrides})


def chunk(*orders: int, doc_id: str = DOC) -> SimpleNamespace:
    return SimpleNamespace(doc_id=doc_id, element_orders=list(orders))


def miss() -> SimpleNamespace:
    return chunk(999)


def test_answer_at_rank_two() -> None:
    r = record([item([10])])

    s = score_list(r.relevant, [miss(), chunk(10), miss()], k=3)

    assert (s.hit, s.reciprocal_rank, s.recall, s.first_answer_rank) == (
        True,
        0.5,
        1.0,
        2,
    )
    assert s.ndcg == pytest.approx(1 / math.log2(3))
    assert s.precision == pytest.approx(1 / 3)


def test_second_copy_of_a_fact_adds_no_credit() -> None:
    r = record([item([10, 20])])

    s = score_list(r.relevant, [chunk(10), chunk(20)], k=2)

    assert (s.found, s.recall, s.ndcg) == (1, 1.0, 1.0)
    assert s.precision == 1.0


def test_same_orders_in_another_filing_do_not_match() -> None:
    r = record([item([10])])

    s = score_list(r.relevant, [chunk(10, doc_id="AAPL_10-K_2022")], k=5)

    assert (s.hit, s.recall, s.precision) == (False, 0.0, 0.0)


def test_hit_and_mrr_need_an_answer_grade_item() -> None:
    r = record([item([10], relevance=3), item([20], relevance=2)])

    s = score_list(r.relevant, [chunk(20), miss()], k=2)

    assert (s.hit, s.reciprocal_rank, s.recall) == (False, 0.0, 0.5)
    assert s.ndcg > 0


def test_k_cuts_the_list() -> None:
    r = record([item([10])])
    ranked = [miss()] * 5 + [chunk(10)]

    assert score_list(r.relevant, ranked, k=5).hit is False
    assert score_list(r.relevant, ranked, k=10).reciprocal_rank == pytest.approx(1 / 6)


def test_ideal_ranking_scores_one() -> None:
    r = record([item([10]), item([20], relevance=2), item([30], relevance=1)])

    s = score_list(r.relevant, [chunk(10), chunk(20), chunk(30)], k=3)

    assert s.ndcg == pytest.approx(1.0)


def grouped() -> GoldenRecord:
    return record(
        [item([10], doc_id="AAPL_10-K_2021"), item([20], doc_id="AAPL_10-K_2022")],
        scope_type="cross_year",
        doc_id=None,
        filters={"ticker": "AAPL"},
        group_by="fiscal_year",
        groups=[2021, 2022],
    )


def test_grouped_hit_needs_every_group_and_metrics_are_macro_averaged() -> None:
    results = {
        2021: [chunk(10, doc_id="AAPL_10-K_2021")],
        2022: [chunk(999, doc_id="AAPL_10-K_2022")],
    }

    s = score_record(grouped(), results, k=5)

    assert s.hit is False
    assert s.recall == 0.5
    assert s.reciprocal_rank == 0.5
    assert s.per_group["2021"].hit and not s.per_group["2022"].hit
    assert s.group_recall == 1.0


def test_grouped_all_groups_hit() -> None:
    results = {
        2021: [chunk(10, doc_id="AAPL_10-K_2021")],
        2022: [miss(), chunk(20, doc_id="AAPL_10-K_2022")],
    }

    s = score_record(grouped(), results, k=5)

    assert s.hit is True
    assert s.reciprocal_rank == pytest.approx(0.75)


def test_missing_group_counts_as_a_miss() -> None:
    s = score_record(grouped(), {2021: [chunk(10, doc_id="AAPL_10-K_2021")]}, k=5)

    assert s.group_recall == 0.5
    assert s.per_group["2022"].retrieved == 0


def test_negative_records_are_not_scored() -> None:
    negative = record(
        [],
        scope_type="negative",
        category="negative",
        expected_answer="Not disclosed in these filings",
        negative_search_terms=["a", "b", "c", "d"],
    )

    with pytest.raises(ValueError, match="negative"):
        score_record(negative, {None: [miss()]}, k=5)
