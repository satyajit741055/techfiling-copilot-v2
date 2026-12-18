from typing import Any

from golden import GoldenRecord
from record_retrieval_eval import (
    discover_groups,
    evaluate_mode,
    print_report,
    query_lines,
    summarize,
    to_filter,
)
from techfiling.retrieval.models import RetrievalFilter, RetrievedChunk, YearRange


def item(doc_id: str, orders: list[int]) -> dict[str, Any]:
    return {
        "match_by": "element_orders",
        "value": orders,
        "relevance": 3,
        "doc_id": doc_id,
        "evidence": "four words of evidence",
        "reason": "test",
    }


def record(**fields: Any) -> GoldenRecord:
    base = {
        "id": "q001",
        "query": "q",
        "scope_type": "single_doc",
        "doc_id": "AAPL_10-K_2021",
        "category": "exact_numeric",
        "difficulty": "easy",
        "expected_answer": "a",
        "relevant": [item("AAPL_10-K_2021", [10])],
    }
    return GoldenRecord.model_validate({**base, **fields})


NEGATIVE = record(
    id="q002",
    scope_type="negative",
    category="negative",
    expected_answer="Not disclosed in these filings",
    relevant=[],
    negative_search_terms=["a", "b", "c", "d"],
)
GROUPED = record(
    id="q003",
    scope_type="cross_year",
    category="trend_explanation",
    doc_id=None,
    filters={"ticker": "AAPL"},
    group_by="fiscal_year",
    groups=[2021, 2022],
    relevant=[item("AAPL_10-K_2021", [10]), item("AAPL_10-K_2022", [20])],
)
DISCOVERY = record(
    id="q004",
    scope_type="cross_company_year",
    category="trend_explanation",
    doc_id=None,
    filters={"fiscal_year": {"gte": 2021, "lte": 2022}},
    group_by="ticker",
    group_limit=2,
    relevant=[item("AAPL_10-K_2021", [10]), item("MSFT_10-K_2021", [30])],
)


def make_chunk(doc_id: str, orders: list[int]) -> RetrievedChunk:
    ticker, _, year = doc_id.split("_")
    return RetrievedChunk(
        chunk_id=f"{doc_id}_c{orders[0]:04d}",
        doc_id=doc_id,
        ticker=ticker,
        fiscal_year=int(year),
        period_end=f"{year}-09-25",
        section="Item 7",
        section_title="MD&A",
        type="text",
        breadcrumb="crumb",
        text="text",
        element_orders=orders,
        score=1.0,
        rank=1,
    )


CORPUS = [
    make_chunk("MSFT_10-K_2021", [30]),
    make_chunk("AAPL_10-K_2021", [99]),
    make_chunk("AAPL_10-K_2021", [10]),
    make_chunk("AAPL_10-K_2022", [20]),
    make_chunk("TSLA_10-K_2021", [40]),
]


def matches(value: Any, spec: Any) -> bool:
    if spec is None:
        return True
    if isinstance(spec, YearRange):
        return spec.gte <= value <= spec.lte
    return value in spec if isinstance(spec, list) else value == spec


class FakeRetriever:
    """Filters CORPUS like Qdrant would and returns it in corpus order."""

    def __init__(self, leak: RetrievedChunk | None = None) -> None:
        self.leak = leak
        self.calls: list[RetrievalFilter | None] = []

    def retrieve(self, query, *, mode, k, filters=None) -> list[RetrievedChunk]:
        self.calls.append(filters)
        f = filters or RetrievalFilter()
        hits = [
            c
            for c in CORPUS
            if matches(c.doc_id, f.doc_id)
            and matches(c.ticker, f.ticker)
            and matches(c.fiscal_year, f.fiscal_year)
        ] + ([self.leak] if self.leak else [])
        return [c.model_copy(update={"rank": i}) for i, c in enumerate(hits[:k], 1)]


def test_to_filter_maps_doc_id_filters_ranges_and_groups() -> None:
    assert to_filter(record()) == RetrievalFilter(doc_id="AAPL_10-K_2021")
    assert to_filter(GROUPED, 2022) == RetrievalFilter(ticker="AAPL", fiscal_year=2022)
    assert to_filter(DISCOVERY) == RetrievalFilter(
        fiscal_year=YearRange(gte=2021, lte=2022)
    )
    assert to_filter(record(scope_type="open_corpus", doc_id=None)) is None


def test_discovery_keeps_first_groups_in_rank_order() -> None:
    assert discover_groups(FakeRetriever(), DISCOVERY, "dense") == ["MSFT", "AAPL"]


def test_evaluate_scores_positives_and_runs_negatives_unscored() -> None:
    rows = evaluate_mode(FakeRetriever(), [record(), NEGATIVE, GROUPED], "dense")
    summary = summarize("dense", rows)

    assert [r["scores"] is None for r in rows] == [False, True, False]
    assert summary["overall"]["positive_queries"] == 2
    assert summary["overall"]["negative_queries"] == 1
    assert rows[0]["scores"][1].hit is False
    assert rows[0]["scores"][3].reciprocal_rank == 0.5
    assert rows[2]["scores"][10].hit is True
    assert summary["metrics_by_k"]["10"]["hit_rate"] == 1.0
    assert summary["overall"]["filter_violations"] == 0


def test_grouped_record_runs_one_search_per_group() -> None:
    retriever = FakeRetriever()

    evaluate_mode(retriever, [GROUPED], "dense")

    assert retriever.calls == [
        RetrievalFilter(ticker="AAPL", fiscal_year=2021),
        RetrievalFilter(ticker="AAPL", fiscal_year=2022),
    ]


def test_chunk_outside_scope_is_a_filter_violation() -> None:
    leak = make_chunk("TSLA_10-K_2021", [40])

    rows = evaluate_mode(FakeRetriever(leak=leak), [record()], "dense")

    assert rows[0]["filter_violations"] == 1


def test_query_lines_keep_grades_of_top_chunks() -> None:
    rows = evaluate_mode(FakeRetriever(), [record(), NEGATIVE], "dense")

    positive, negative = query_lines("dense", rows)

    assert [t["grade"] for t in positive["top"]] == [0, 3]
    assert positive["first_answer_rank"] == 2
    assert negative["metrics"] is None


def test_report_prints_every_metric_at_every_k(capsys) -> None:
    rows = evaluate_mode(FakeRetriever(), [record(), NEGATIVE, GROUPED], "dense")

    print_report([summarize("dense", rows)])

    out = capsys.readouterr().out
    assert "Overall by k (2 scored queries)" in out
    for label in ("Hit rate (answer in top k)", "MRR", "Recall", "nDCG", "Precision"):
        assert label in out
    assert "k=1" in out and "k=10" in out


def test_summary_has_every_metric_at_every_k_in_every_breakdown() -> None:
    rows = evaluate_mode(FakeRetriever(), [record(), NEGATIVE, GROUPED], "dense")

    s = summarize("dense", rows)

    assert set(s["metrics_by_k"]) == {"1", "3", "5", "10"}
    k5 = s["metrics_by_k"]["5"]
    for name in ("hit_rate", "mrr", "recall", "precision", "ndcg"):
        assert name in k5 and f"{name}_std" in k5
    assert k5["total_queries"] == 3 and k5["grouped_queries"] == 1
    assert k5["group_recall"] == 1.0
    assert s["overall"]["k"] == 5 and s["overall"]["hit_rate"] == k5["hit_rate"]
    for field in (
        "metrics_by_category",
        "metrics_by_difficulty",
        "metrics_by_scope_type",
        "metrics_by_doc",
    ):
        for cell in s[field].values():
            assert set(cell) == {"1", "3", "5", "10"}
    assert "recall" not in s["metrics_by_category"]["negative"]["5"]
    assert set(s["metrics_by_doc"]) == {"AAPL_10-K_2021", "cross_year"}
