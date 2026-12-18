import io
import json
import sys
from collections.abc import Iterator, Sequence

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from techfiling.retrieval.models import RetrievalFilter, RetrievedChunk, YearRange
from techfiling.retrieval.rerank import rerank
from techfiling.retrieval.retriever import Retriever, main
from techfiling.retrieval.search import (
    SPARSE_VECTOR,
    search_dense,
    search_hybrid,
    search_sparse,
    to_qdrant_filter,
)
from techfiling.vector_store.qdrant import DENSE_VECTOR, point_id

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

COLLECTION = "test"
AAPL_21 = RetrievalFilter(doc_id="AAPL_10-K_2021")


def payload(doc_id: str, i: int, text: str) -> dict:
    ticker, form, year = doc_id.split("_")
    return {
        "chunk_id": f"{doc_id}_c{i:04d}",
        "doc_id": doc_id,
        "ticker": ticker,
        "form": form,
        "fiscal_year": int(year),
        "period_end": f"{year}-09-25",
        "section": "Item 7",
        "section_title": "MD&A",
        "type": "text",
        "breadcrumb": f"{ticker} {form} {year} > Item 7",
        "text": text,
        "element_orders": [i + 10],
    }


# (payload, dense vector, sparse term ids)
POINTS = [
    (payload("AAPL_10-K_2021", 0, "iphone sales"), [1.0, 0.0, 0.0, 0.0], [1]),
    (payload("AAPL_10-K_2021", 1, "services growth"), [0.9, 0.1, 0.0, 0.0], [2]),
    (payload("AAPL_10-K_2022", 0, "iphone sales"), [1.0, 0.0, 0.0, 0.0], [1]),
    (payload("MSFT_10-K_2021", 0, "azure growth"), [0.0, 1.0, 0.0, 0.0], [3]),
]
DENSE_Q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def sparse(*terms: int) -> models.SparseVector:
    return models.SparseVector(indices=list(terms), values=[1.0] * len(terms))


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    c.create_collection(
        COLLECTION,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    c.upsert(
        COLLECTION,
        [
            models.PointStruct(
                id=point_id(p["chunk_id"]),
                vector={DENSE_VECTOR: dense, SPARSE_VECTOR: sparse(*terms)},
                payload=p,
            )
            for p, dense, terms in POINTS
        ],
        wait=True,
    )
    yield c
    c.close()


class FakeEmbedder:
    backend = "fake"
    model_name = "fake-dense"
    query_prefix = ""

    def encode_query(self, query: str) -> np.ndarray:
        return DENSE_Q


class FakeSparseEncoder:
    model_name = "fake-bm25"

    def encode_query(self, query: str) -> models.SparseVector:
        return sparse(2)


class FakeReranker:
    """Scores 'iphone' chunks highest; records how many candidates it saw."""

    backend = "fake"
    model_name = "fake-ce"

    def __init__(self) -> None:
        self.seen: list[int] = []

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        self.seen.append(len(documents))
        return np.array(
            [2.0 if "iphone" in d else 0.5 for d in documents], dtype=np.float32
        )


def retriever(client: QdrantClient, **kwargs) -> Retriever:
    return Retriever(client, COLLECTION, FakeEmbedder(), **kwargs)


def ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


# --- filters ---


def test_empty_filter_means_no_filter() -> None:
    assert to_qdrant_filter(None) is None
    assert to_qdrant_filter(RetrievalFilter()) is None


def test_filter_translates_value_list_and_range() -> None:
    f = to_qdrant_filter(
        RetrievalFilter(
            doc_id="AAPL_10-K_2021",
            ticker=["AAPL", "MSFT"],
            fiscal_year=YearRange(gte=2021, lte=2023),
        )
    )
    by_key = {c.key: c for c in f.must}
    assert by_key["doc_id"].match == models.MatchValue(value="AAPL_10-K_2021")
    assert by_key["ticker"].match == models.MatchAny(any=["AAPL", "MSFT"])
    assert by_key["fiscal_year"].range == models.Range(gte=2021, lte=2023)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ticker": []},
        {"fiscal_year": {"gte": 2024, "lte": 2021}},
        {"tickers": "AAPL"},
    ],
)
def test_bad_filter_fails_fast(kwargs) -> None:
    with pytest.raises(ValidationError):
        RetrievalFilter.model_validate(kwargs)


# --- search stage ---


def test_dense_returns_ranked_chunks_inside_the_filter(client) -> None:
    chunks = search_dense(client, COLLECTION, DENSE_Q, limit=10, filters=AAPL_21)
    assert ids(chunks) == ["AAPL_10-K_2021_c0000", "AAPL_10-K_2021_c0001"]
    assert [c.rank for c in chunks] == [1, 2]
    assert chunks[0].score > chunks[1].score


def test_dense_without_filter_leaks_other_years(client) -> None:
    chunks = search_dense(client, COLLECTION, DENSE_Q, limit=10)
    assert "AAPL_10-K_2022_c0000" in ids(chunks)[:2]


def test_dense_year_range_filter(client) -> None:
    f = RetrievalFilter(fiscal_year=YearRange(gte=2022, lte=2022))
    assert ids(search_dense(client, COLLECTION, DENSE_Q, limit=10, filters=f)) == [
        "AAPL_10-K_2022_c0000"
    ]


def test_sparse_matches_only_chunks_with_the_query_terms(client) -> None:
    assert ids(search_sparse(client, COLLECTION, sparse(2), limit=10)) == [
        "AAPL_10-K_2021_c0001"
    ]


def test_hybrid_rrf_promotes_the_chunk_both_branches_found(client) -> None:
    # dense ranks c0000 > c0001; BM25 finds only c0001 -> RRF puts c0001 first.
    chunks = search_hybrid(
        client,
        COLLECTION,
        DENSE_Q,
        sparse(2),
        limit=10,
        prefetch_limit=10,
        filters=AAPL_21,
    )
    assert ids(chunks) == ["AAPL_10-K_2021_c0001", "AAPL_10-K_2021_c0000"]
    assert {c.doc_id for c in chunks} == {"AAPL_10-K_2021"}


# --- rerank stage ---


def make_chunk(i: int, text: str) -> RetrievedChunk:
    return RetrievedChunk.from_payload(
        payload("AAPL_10-K_2021", i, text), score=0.1, rank=i + 1
    )


def test_rerank_reorders_renumbers_and_cuts_to_k() -> None:
    candidates = [
        make_chunk(0, "services"),
        make_chunk(1, "iphone"),
        make_chunk(2, "x"),
    ]
    out = rerank(FakeReranker(), "q", candidates, k=2)
    assert [c.chunk_id for c in out] == [candidates[1].chunk_id, candidates[0].chunk_id]
    assert [(c.rank, c.score) for c in out] == [(1, 2.0), (2, 0.5)]
    assert candidates[1].rank == 2


def test_rerank_empty_and_score_count_mismatch() -> None:
    assert rerank(FakeReranker(), "q", [], k=5) == []

    class Broken(FakeReranker):
        def score(self, query, documents):
            return np.zeros(len(documents) + 1, dtype=np.float32)

    with pytest.raises(ValueError, match="scores"):
        rerank(Broken(), "q", [make_chunk(0, "a")], k=1)


# --- Retriever wiring ---


def test_retrieve_dense_respects_k(client) -> None:
    assert len(retriever(client).retrieve("q", mode="dense", k=1)) == 1


def test_retrieve_hybrid_rerank_reranks_candidate_limit_then_cuts_to_k(client) -> None:
    reranker = FakeReranker()
    r = retriever(
        client,
        sparse_encoder=FakeSparseEncoder(),
        reranker=reranker,
        candidate_limit=3,
    )
    out = r.retrieve("q", mode="hybrid_rerank", k=2)
    assert reranker.seen == [3]
    assert len(out) == 2
    assert all("iphone" in c.text for c in out)
    assert [c.rank for c in out] == [1, 2]


@pytest.mark.parametrize(
    ("query", "mode", "k", "message"),
    [
        ("  ", "dense", 5, "empty"),
        ("q", "dense", 0, "k must be"),
        ("q", "sparse", 5, "sparse encoder"),
        ("q", "hybrid", 5, "sparse encoder"),
        ("q", "hybrid_rerank", 5, "reranker"),
        ("q", "bm25", 5, "Unknown retrieval mode"),
    ],
)
def test_retrieve_rejects_bad_calls(client, query, mode, k, message) -> None:
    with pytest.raises(ValueError, match=message):
        retriever(client).retrieve(query, mode=mode, k=k)


# --- CLI ---


def run_cli(client, monkeypatch, *argv: str, **retriever_kwargs) -> dict:
    captured: dict = {}

    def fake_from_settings(**kwargs) -> Retriever:
        captured.update(kwargs)
        return retriever(client, **retriever_kwargs)

    monkeypatch.setattr(Retriever, "from_settings", staticmethod(fake_from_settings))
    monkeypatch.setattr(sys, "argv", ["retriever", *argv])
    main()
    return captured


def test_cli_builds_filters_and_loads_only_needed_models(
    client, monkeypatch, capsys
) -> None:
    captured = run_cli(
        client,
        monkeypatch,
        "iphone",
        "--mode",
        "dense",
        "-k",
        "1",
        "--ticker",
        "AAPL",
        "--year-range",
        "2022",
        "2022",
    )

    out = capsys.readouterr().out
    assert "AAPL_10-K_2022_c0000" in out
    assert "AAPL_10-K_2021" not in out
    assert captured == {
        "load_sparse": False,
        "load_reranker": False,
        "candidate_limit": None,
    }


def test_cli_json_output_respects_doc_filter(client, monkeypatch, capsys) -> None:
    run_cli(
        client,
        monkeypatch,
        "iphone",
        "--mode",
        "dense",
        "--doc-id",
        "AAPL_10-K_2021",
        "--json",
    )

    hits = json.loads(capsys.readouterr().out)
    assert [h["rank"] for h in hits] == [1, 2]
    assert {h["doc_id"] for h in hits} == {"AAPL_10-K_2021"}


# --- explain ---


def test_explain_reports_rank_and_score_per_stage(client) -> None:
    explained = retriever(client, sparse_encoder=FakeSparseEncoder()).explain(
        "q", filters=AAPL_21
    )

    assert set(explained) == {"dense", "sparse", "hybrid"}
    assert explained["dense"]["AAPL_10-K_2021_c0000"][0] == 1
    assert explained["dense"]["AAPL_10-K_2021_c0001"][0] == 2
    assert list(explained["sparse"]) == ["AAPL_10-K_2021_c0001"]
    assert explained["hybrid"]["AAPL_10-K_2021_c0001"][0] == 1


def test_explain_without_bm25_is_dense_only(client) -> None:
    assert set(retriever(client).explain("q")) == {"dense"}


def test_cli_explain_prints_why_line(client, monkeypatch, capsys) -> None:
    captured = run_cli(
        client,
        monkeypatch,
        "q",
        "--mode",
        "dense",
        "--doc-id",
        "AAPL_10-K_2021",
        "--explain",
        sparse_encoder=FakeSparseEncoder(),
    )

    out = capsys.readouterr().out
    assert captured["load_sparse"] is True
    assert "why: dense #1 (1.0000) | sparse >100 | hybrid #2" in out
    assert "why: dense #2" in out
    assert "sparse #1" in out


def test_cli_explain_json_marks_missing_stage_as_null(
    client, monkeypatch, capsys
) -> None:
    run_cli(
        client,
        monkeypatch,
        "q",
        "--mode",
        "dense",
        "--doc-id",
        "AAPL_10-K_2021",
        "--explain",
        "--json",
        sparse_encoder=FakeSparseEncoder(),
    )

    first, second = json.loads(capsys.readouterr().out)
    assert first["explain"]["sparse"] is None
    assert first["explain"]["dense"]["rank"] == 1
    assert second["explain"]["sparse"]["rank"] == 1


def test_cli_prints_non_cp1252_text_when_stdout_is_redirected(
    client, monkeypatch
) -> None:
    # Redirected output on Windows defaults to cp1252, which has no "☒" (cover pages use it).
    buffer = io.BytesIO()
    stdout = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    box = payload("AAPL_10-K_2021", 9, "☒ ANNUAL REPORT")
    client.upsert(
        COLLECTION,
        [
            models.PointStruct(
                id=point_id(box["chunk_id"]),
                vector={DENSE_VECTOR: [1.0, 0.0, 0.0, 0.0], SPARSE_VECTOR: sparse(9)},
                payload=box,
            )
        ],
        wait=True,
    )

    run_cli(client, monkeypatch, "q", "--mode", "dense", "--doc-id", "AAPL_10-K_2021")
    stdout.flush()

    assert "☒ ANNUAL REPORT" in buffer.getvalue().decode("utf-8")


# --- deterministic tie-break ---


def test_hybrid_breaks_rrf_ties_by_dense_score_not_chunk_id() -> None:
    # c0001: dense #2, BM25 #1.  c0002: dense #1, BM25 #2.  Same RRF score (1/2 + 1/3).
    # chunk_id order would put c0001 first; the dense tie-break must put c0002 first.
    c = QdrantClient(":memory:")
    c.create_collection(
        "ties",
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    points = [
        (payload("AAPL_10-K_2021", 1, "b"), [0.9, 0.1, 0.0, 0.0], 1.0),
        (payload("AAPL_10-K_2021", 2, "a"), [1.0, 0.0, 0.0, 0.0], 0.5),
    ]
    c.upsert(
        "ties",
        [
            models.PointStruct(
                id=point_id(p["chunk_id"]),
                vector={
                    DENSE_VECTOR: dense,
                    SPARSE_VECTOR: models.SparseVector(indices=[5], values=[weight]),
                },
                payload=p,
            )
            for p, dense, weight in points
        ],
        wait=True,
    )

    for _ in range(3):
        hits = search_hybrid(c, "ties", DENSE_Q, sparse(5), limit=2, prefetch_limit=10)
        assert hits[0].score == hits[1].score
        assert ids(hits) == ["AAPL_10-K_2021_c0002", "AAPL_10-K_2021_c0001"]
    top1 = search_hybrid(c, "ties", DENSE_Q, sparse(5), limit=1, prefetch_limit=10)
    assert ids(top1) == ["AAPL_10-K_2021_c0002"]
    c.close()
