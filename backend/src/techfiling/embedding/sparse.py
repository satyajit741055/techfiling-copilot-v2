"""BM25 sparse vectors (fastembed ``Qdrant/bm25``) for indexing and queries.

The client turns text into term weights: tokenize, drop stopwords, stem, hash each term to
an id, and weight it with the BM25 term-frequency formula. Qdrant multiplies in the IDF from
its own collection statistics (``modifier=IDF``). Index and query must use the same encoder.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from qdrant_client import models

from techfiling.core.config import Settings, get_settings

DEFAULT_AVG_LEN = 256.0


def _to_qdrant(embedding: Any) -> models.SparseVector:
    return models.SparseVector(
        indices=embedding.indices.tolist(), values=embedding.values.tolist()
    )


class Bm25Encoder:
    """Wraps fastembed's BM25 model and returns Qdrant ``SparseVector``s."""

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: str | Path,
        avg_len: float = DEFAULT_AVG_LEN,
        model: Any | None = None,
    ) -> None:
        if model is None:
            from fastembed import SparseTextEmbedding

            model = SparseTextEmbedding(
                model_name, cache_dir=str(cache_dir), avg_len=avg_len
            )
        self.model = model
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.avg_len = avg_len

    def encode_documents(
        self, texts: Sequence[str], batch_size: int = 256
    ) -> list[models.SparseVector]:
        """Term weights per document (BM25 TF part, normalised by ``avg_len``)."""
        return [
            _to_qdrant(e) for e in self.model.embed(list(texts), batch_size=batch_size)
        ]

    def encode_query(self, query: str) -> models.SparseVector:
        """The query's unique terms, each with weight 1 (IDF is applied by Qdrant)."""
        return _to_qdrant(next(iter(self.model.query_embed(query))))

    def doc_length(self, text: str) -> int:
        """Terms BM25 counts for ``text``: tokens left after stopword removal."""
        from fastembed.common.utils import remove_non_alphanumeric

        bm25 = self.model.model
        return len(bm25._stem(bm25.tokenizer.tokenize(remove_non_alphanumeric(text))))

    def fitted(self, texts: Sequence[str]) -> Bm25Encoder:
        """Return an encoder whose ``avg_len`` is the mean document length of ``texts``.

        BM25 normalises term frequency by ``|d| / avg_len``. Qdrant cannot do this part,
        so the corpus mean has to be set here at index time (fastembed defaults to 256).
        """
        if not texts:
            raise ValueError("Cannot fit avg_len on zero documents")
        avg_len = round(fmean(self.doc_length(t) for t in texts), 2)
        return Bm25Encoder(self.model_name, cache_dir=self.cache_dir, avg_len=avg_len)

    def info(self) -> dict[str, Any]:
        """Settings to store in collection metadata, so queries can check compatibility."""
        bm25 = self.model.model
        return {
            "name": self.model_name,
            "k": bm25.k,
            "b": bm25.b,
            "avg_len": self.avg_len,
        }


def create_sparse_encoder(
    settings: Settings | None = None, *, avg_len: float = DEFAULT_AVG_LEN
) -> Bm25Encoder:
    """Return the configured BM25 encoder (``avg_len`` only affects document vectors)."""
    settings = settings or get_settings()
    return Bm25Encoder(
        settings.sparse_model, cache_dir=settings.fastembed_cache_dir, avg_len=avg_len
    )
