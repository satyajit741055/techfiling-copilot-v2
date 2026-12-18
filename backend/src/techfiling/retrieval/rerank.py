"""Second stage: rescore candidates with a cross-encoder and keep the best k."""

from collections.abc import Sequence

import numpy as np

from techfiling.model_runtime.types import Reranker
from techfiling.retrieval.models import RetrievedChunk


def rerank_text(chunk: RetrievedChunk) -> str:
    """The text the cross-encoder reads: breadcrumb for context, then the chunk."""
    return f"{chunk.breadcrumb}\n\n{chunk.text}"


def rerank(
    reranker: Reranker,
    query: str,
    candidates: Sequence[RetrievedChunk],
    *,
    k: int,
) -> list[RetrievedChunk]:
    """Return the top ``k`` candidates by cross-encoder score, re-ranked from 1.

    Raises:
        ValueError: If the reranker returns a different number of scores than candidates.
    """
    if not candidates:
        return []
    scores = np.asarray(
        reranker.score(query, [rerank_text(c) for c in candidates]), dtype=np.float32
    )
    if scores.shape != (len(candidates),):
        raise ValueError(
            f"Reranker returned {scores.shape} scores for {len(candidates)} candidates"
        )
    order = np.argsort(-scores, kind="stable")[:k]
    return [
        candidates[i].model_copy(update={"score": float(scores[i]), "rank": rank})
        for rank, i in enumerate(order, start=1)
    ]
