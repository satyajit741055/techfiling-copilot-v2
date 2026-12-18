"""The single retrieval entry point used by generation, the API and the eval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import get_args

from qdrant_client import QdrantClient

from techfiling.core.config import Settings, get_settings
from techfiling.embedding.sparse import create_sparse_encoder
from techfiling.model_runtime.factory import (
    check_index_compatibility,
    create_embedder,
    create_reranker,
)
from techfiling.model_runtime.types import Embedder, Reranker
from techfiling.retrieval.models import (
    RetrievalFilter,
    RetrievalMode,
    RetrievedChunk,
    YearRange,
)
from techfiling.retrieval.rerank import rerank
from techfiling.retrieval.search import (
    SparseEncoder,
    search_dense,
    search_hybrid,
    search_sparse,
)
from techfiling.vector_store.qdrant import collection_metadata, get_client

logger = logging.getLogger(__name__)

DEFAULT_CANDIDATE_LIMIT: int = Settings.model_fields[
    "retrieval_candidate_limit"
].default


class Retriever:
    """Owns the Qdrant client and the query-time models (loaded once) and runs the stages.

    Modes:
        dense / sparse: one query, top ``k``.
        hybrid: dense + BM25 prefetch (``candidate_limit`` each), RRF fusion, top ``k``.
        hybrid_rerank: hybrid top ``candidate_limit``, then the cross-encoder keeps top ``k``.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        *,
        sparse_encoder: SparseEncoder | None = None,
        reranker: Reranker | None = None,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    ) -> None:
        if candidate_limit < 1:
            raise ValueError(f"candidate_limit must be >= 1, got {candidate_limit}")
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder
        self.reranker = reranker
        self.candidate_limit = candidate_limit

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        load_sparse: bool = True,
        load_reranker: bool = True,
        candidate_limit: int | None = None,
    ) -> Retriever:
        """Build from config and fail fast if the models cannot query the indexed collection.

        The BM25 encoder is loaded only if the collection has BM25 vectors; without it the
        sparse and hybrid modes raise. ``candidate_limit`` defaults to RETRIEVAL_CANDIDATE_LIMIT.

        Raises:
            ValueError: If the collection has no embedding metadata, or the embedder or
                sparse model does not match the one the collection was built with.
        """
        settings = settings or get_settings()
        client = get_client(settings)
        collection = settings.qdrant_collection
        embedder = create_embedder(settings=settings)
        metadata = collection_metadata(client, collection)
        dimension = metadata.get("embedding_model", {}).get("dimension")
        if dimension is None:
            raise ValueError(
                f"Collection {collection!r} has no embedding_model metadata; rebuild the index"
            )
        check_index_compatibility(metadata, embedder, dimension)
        sparse_encoder = None
        sparse_info = metadata.get("sparse_model")
        if load_sparse and sparse_info is None:
            logger.warning(
                "Collection %r has no BM25 vectors; sparse and hybrid modes are unavailable",
                collection,
            )
        elif load_sparse:
            if sparse_info["name"] != settings.sparse_model:
                raise ValueError(
                    f"Collection {collection!r} has {sparse_info['name']!r} sparse vectors "
                    f"but SPARSE_MODEL is {settings.sparse_model!r}"
                )
            sparse_encoder = create_sparse_encoder(settings)
        return cls(
            client,
            collection,
            embedder,
            sparse_encoder=sparse_encoder,
            reranker=create_reranker(settings=settings) if load_reranker else None,
            candidate_limit=candidate_limit or settings.retrieval_candidate_limit,
        )

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        k: int = 10,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top ``k`` chunks for ``query`` within ``filters``, best first.

        Raises:
            ValueError: On an empty query, ``k < 1``, an unknown mode, or a mode whose
                model (sparse encoder or reranker) was not provided.
        """
        if not query.strip():
            raise ValueError("query is empty")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        start = time.perf_counter()
        if mode == "dense":
            chunks = search_dense(
                self.client,
                self.collection,
                self.embedder.encode_query(query),
                limit=k,
                filters=filters,
            )
        elif mode == "sparse":
            chunks = search_sparse(
                self.client,
                self.collection,
                self._sparse_encoder(mode).encode_query(query),
                limit=k,
                filters=filters,
            )
        elif mode in ("hybrid", "hybrid_rerank"):
            reranker = self._reranker(mode) if mode == "hybrid_rerank" else None
            limit = k if reranker is None else max(k, self.candidate_limit)
            chunks = search_hybrid(
                self.client,
                self.collection,
                self.embedder.encode_query(query),
                self._sparse_encoder(mode).encode_query(query),
                limit=limit,
                prefetch_limit=max(limit, self.candidate_limit),
                filters=filters,
            )
            if reranker is not None:
                chunks = rerank(reranker, query, chunks, k=k)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode!r}")
        logger.debug(
            "retrieve mode=%s k=%d filters=%s hits=%d ms=%.1f",
            mode,
            k,
            filters,
            len(chunks),
            (time.perf_counter() - start) * 1000,
        )
        return chunks

    def explain(
        self,
        query: str,
        *,
        filters: RetrievalFilter | None = None,
        depth: int = 100,
    ) -> dict[str, dict[str, tuple[int, float]]]:
        """Rank and score of each chunk in every first-stage list, for debugging a result.

        Returns ``{stage: {chunk_id: (rank, score)}}`` for ``dense`` and, when the BM25
        encoder is loaded, ``sparse`` and ``hybrid`` (the RRF list before reranking, with
        the prefetch ``retrieve`` uses). Only the top ``depth`` of each list is included.
        """
        dense_vector = self.embedder.encode_query(query)
        lists = {
            "dense": search_dense(
                self.client, self.collection, dense_vector, limit=depth, filters=filters
            )
        }
        if self.sparse_encoder is not None:
            sparse_vector = self.sparse_encoder.encode_query(query)
            lists["sparse"] = search_sparse(
                self.client,
                self.collection,
                sparse_vector,
                limit=depth,
                filters=filters,
            )
            lists["hybrid"] = search_hybrid(
                self.client,
                self.collection,
                dense_vector,
                sparse_vector,
                limit=depth,
                prefetch_limit=self.candidate_limit,
                filters=filters,
            )
        return {
            stage: {c.chunk_id: (c.rank, c.score) for c in chunks}
            for stage, chunks in lists.items()
        }

    def _sparse_encoder(self, mode: str) -> SparseEncoder:
        if self.sparse_encoder is None:
            raise ValueError(
                f"Mode {mode!r} needs a sparse encoder (and a collection with BM25 vectors)"
            )
        return self.sparse_encoder

    def _reranker(self, mode: str) -> Reranker:
        if self.reranker is None:
            raise ValueError(f"Mode {mode!r} needs a reranker")
        return self.reranker


def _one_or_many[T](values: list[T] | None) -> T | list[T] | None:
    if not values:
        return None
    return values[0] if len(values) == 1 else values


type Explained = dict[str, dict[str, tuple[int, float]]]


def _explain_line(chunk_id: str, explained: Explained, depth: int) -> str:
    parts = []
    for stage, ranks in explained.items():
        hit = ranks.get(chunk_id)
        parts.append(
            f"{stage} #{hit[0]} ({hit[1]:.4f})" if hit else f"{stage} >{depth}"
        )
    return " | ".join(parts)


def _print_hits(
    hits: list[RetrievedChunk],
    chars: int,
    explained: Explained | None = None,
    depth: int = 0,
) -> None:
    for c in hits:
        print(
            f"{c.rank:>2}. {c.score:8.4f}  {c.chunk_id}  {c.section}  {c.type}  "
            f"(period end {c.period_end})"
        )
        if explained:
            print(f"    why: {_explain_line(c.chunk_id, explained, depth)}")
        print(f"    {c.breadcrumb}")
        if chars:
            text = " ".join(c.text.split())
            print(f"    {text[:chars]}{'...' if len(text) > chars else ''}")
        print()


def main() -> None:
    """Run one query from the command line and print the ranked chunks."""
    parser = argparse.ArgumentParser(
        description="Query the served Qdrant collection with the retriever"
    )
    parser.add_argument("query", help="the question, in quotes")
    parser.add_argument(
        "--mode", choices=get_args(RetrievalMode), default="hybrid_rerank"
    )
    parser.add_argument("-k", type=int, default=5, help="results to return")
    parser.add_argument(
        "--doc-id", nargs="+", help="one or more filings, e.g. AAPL_10-K_2021"
    )
    parser.add_argument("--ticker", nargs="+", help="e.g. AAPL MSFT")
    years = parser.add_mutually_exclusive_group()
    years.add_argument("--year", type=int, nargs="+", help="fiscal year(s)")
    years.add_argument(
        "--year-range", type=int, nargs=2, metavar=("FROM", "TO"), help="inclusive"
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        help="hybrid prefetch / rerank candidates (default: RETRIEVAL_CANDIDATE_LIMIT)",
    )
    parser.add_argument(
        "--chars", type=int, default=300, help="text preview length (0 = none)"
    )
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="show each hit's rank and score in the dense, sparse and hybrid lists",
    )
    parser.add_argument(
        "--explain-depth",
        type=int,
        default=100,
        help="how deep to look in each list for --explain",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="debug logs (stage timings)"
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    if args.verbose:
        logging.getLogger("techfiling").setLevel(logging.DEBUG)

    year_range = args.year_range
    filters = RetrievalFilter(
        doc_id=_one_or_many(args.doc_id),
        ticker=_one_or_many(args.ticker),
        fiscal_year=YearRange(gte=year_range[0], lte=year_range[1])
        if year_range
        else _one_or_many(args.year),
    )
    retriever = Retriever.from_settings(
        load_sparse=args.mode != "dense" or args.explain,
        load_reranker=args.mode == "hybrid_rerank",
        candidate_limit=args.candidate_limit,
    )
    start = time.perf_counter()
    hits = retriever.retrieve(args.query, mode=args.mode, k=args.k, filters=filters)
    elapsed_ms = (time.perf_counter() - start) * 1000
    explained = (
        retriever.explain(args.query, filters=filters, depth=args.explain_depth)
        if args.explain
        else None
    )

    if args.json:
        records = [c.model_dump(mode="json") for c in hits]
        if explained:
            for record in records:
                record["explain"] = {
                    stage: dict(
                        zip(("rank", "score"), ranks[record["chunk_id"]], strict=True)
                    )
                    if record["chunk_id"] in ranks
                    else None
                    for stage, ranks in explained.items()
                }
        print(json.dumps(records, indent=2))
        return
    active = filters.model_dump(exclude_none=True) or "none"
    print(
        f"\nmode={args.mode}  k={args.k}  filters={active}  "
        f"collection={retriever.collection}  {elapsed_ms:.0f} ms\n"
    )
    _print_hits(hits, args.chars, explained, args.explain_depth)


if __name__ == "__main__":
    main()
