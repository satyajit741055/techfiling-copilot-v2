"""Candidate generation: dense, sparse (BM25) and hybrid (RRF) queries against Qdrant."""

from typing import Any, Protocol

import numpy as np
from qdrant_client import QdrantClient, models

from techfiling.retrieval.models import RetrievalFilter, RetrievedChunk, YearRange
from techfiling.vector_store.qdrant import DENSE_VECTOR, SPARSE_VECTOR

TIE_FETCH_EXTRA = 10


class SparseEncoder(Protocol):
    """Turns a query into BM25 term weights. Must match the encoder used at index time."""

    model_name: str

    def encode_query(self, query: str) -> models.SparseVector: ...


def _condition(key: str, value: Any) -> models.FieldCondition:
    if isinstance(value, YearRange):
        return models.FieldCondition(
            key=key, range=models.Range(gte=value.gte, lte=value.lte)
        )
    if isinstance(value, list):
        return models.FieldCondition(key=key, match=models.MatchAny(any=value))
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def to_qdrant_filter(filters: RetrievalFilter | None) -> models.Filter | None:
    """Translate a ``RetrievalFilter`` into a Qdrant filter, or None when it filters nothing."""
    if filters is None:
        return None
    conditions = [_condition(key, value) for key, value in filters if value is not None]
    return models.Filter(must=conditions) if conditions else None


def _to_chunks(points: list[models.ScoredPoint]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk.from_payload(p.payload or {}, score=p.score, rank=rank)
        for rank, p in enumerate(points, start=1)
    ]


def _query(
    client: QdrantClient, collection: str, **kwargs: Any
) -> list[RetrievedChunk]:
    return _to_chunks(
        client.query_points(collection, with_payload=True, **kwargs).points
    )


def search_dense(
    client: QdrantClient,
    collection: str,
    vector: np.ndarray,
    *,
    limit: int,
    filters: RetrievalFilter | None = None,
) -> list[RetrievedChunk]:
    """Nearest neighbours of the query embedding (cosine), best first."""
    return _query(
        client,
        collection,
        query=np.asarray(vector, dtype=np.float32).tolist(),
        using=DENSE_VECTOR,
        query_filter=to_qdrant_filter(filters),
        limit=limit,
    )


def search_sparse(
    client: QdrantClient,
    collection: str,
    vector: models.SparseVector,
    *,
    limit: int,
    filters: RetrievalFilter | None = None,
) -> list[RetrievedChunk]:
    """BM25 ranking of the query terms (Qdrant applies IDF), best first."""
    return _query(
        client,
        collection,
        query=vector,
        using=SPARSE_VECTOR,
        query_filter=to_qdrant_filter(filters),
        limit=limit,
    )


def search_hybrid(
    client: QdrantClient,
    collection: str,
    dense_vector: np.ndarray,
    sparse_vector: models.SparseVector,
    *,
    limit: int,
    prefetch_limit: int,
    filters: RetrievalFilter | None = None,
) -> list[RetrievedChunk]:
    """Dense and BM25 candidates fused server-side with Reciprocal Rank Fusion.

    The filter is set on each prefetch, so both branches rank only in-scope chunks before
    fusion. ``score`` is the RRF score, ``sum(1 / (2 + rank))`` over the branches with
    0-based ranks (Qdrant's default k=2): compare it only within one result list.

    Ties are broken deterministically: RRF score, then dense (cosine) score, then
    ``chunk_id``. RRF ties are common (dense #1 / BM25 #3 scores the same as dense #3 /
    BM25 #1) and Qdrant does not fix their order, so without this the same query could
    rank differently between runs. ``TIE_FETCH_EXTRA`` more results are fetched so ties
    at the cut-off are sorted before cutting. A chunk found only by BM25 has no dense
    score and loses ties to chunks the dense branch also found.
    """
    query_filter = to_qdrant_filter(filters)
    dense = np.asarray(dense_vector, dtype=np.float32).tolist()
    dense_scores = {
        p.id: p.score
        for p in client.query_points(
            collection,
            query=dense,
            using=DENSE_VECTOR,
            query_filter=query_filter,
            limit=prefetch_limit,
            with_payload=False,
        ).points
    }
    fused = client.query_points(
        collection,
        prefetch=[
            models.Prefetch(
                query=dense,
                using=DENSE_VECTOR,
                filter=query_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=sparse_vector,
                using=SPARSE_VECTOR,
                filter=query_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=query_filter,
        limit=limit + TIE_FETCH_EXTRA,
        with_payload=True,
    ).points
    ordered = sorted(
        fused,
        key=lambda p: (
            -p.score,
            -dense_scores.get(p.id, float("-inf")),
            (p.payload or {}).get("chunk_id", ""),
        ),
    )
    return _to_chunks(ordered[:limit])
