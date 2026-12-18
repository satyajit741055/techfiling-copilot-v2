"""Qdrant collection layout for chunk vectors: names, point ids, payload, indexes, aliases.

Indexing (offline) and retrieval (online) both use this module, so the layout is
defined in one place. It knows nothing about files, manifests or CLI arguments.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from techfiling.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "ticker": models.PayloadSchemaType.KEYWORD,
    "form": models.PayloadSchemaType.KEYWORD,
    "section": models.PayloadSchemaType.KEYWORD,
    "type": models.PayloadSchemaType.KEYWORD,
    "table_id": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
}
REQUIRED_PAYLOAD_FIELDS = ("chunk_id", "doc_id", "ticker", "fiscal_year")
PAYLOAD_EXCLUDED_FIELDS = frozenset({"embed_text"})
SELF_MATCH_MIN_SCORE = 0.999

_POINT_ID_NAMESPACE = uuid.UUID("1d7e2e9c-f2d4-45ff-8527-fd4bfa04f31b")
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def get_client(settings: Settings | None = None) -> QdrantClient:
    """Return a client for the configured Qdrant server."""
    settings = settings or get_settings()
    return QdrantClient(url=settings.qdrant_url)


def point_id(chunk_id: str) -> str:
    """Return the same UUID for a chunk on every run, so re-upserts never duplicate."""
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


def collection_name(
    base: str, chunk_run: str, model_name: str, sparse_model: str | None = None
) -> str:
    """Return ``<base>_<chunk_run>_<model>[_<sparse_model>]`` with characters Qdrant may reject replaced."""
    name = f"{base}_{chunk_run}_{model_name}"
    if sparse_model:
        name = f"{name}_{sparse_model}"
    return _UNSAFE_NAME_CHARS.sub("_", name)


def field_filter(**fields: Any) -> models.Filter:
    """Return a filter that requires every ``field == value`` pair."""
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in fields.items()
        ]
    )


def build_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    """Return the chunk fields stored on its point.

    ``embed_text`` is dropped: it is breadcrumb + text, and only the embedder reads it.

    Raises:
        ValueError: If a field used for filtering or citations is missing.
    """
    missing = [f for f in REQUIRED_PAYLOAD_FIELDS if chunk.get(f) is None]
    if missing:
        raise ValueError(
            f"Chunk {chunk.get('chunk_id')!r} is missing payload fields {missing}"
        )
    return {k: v for k, v in chunk.items() if k not in PAYLOAD_EXCLUDED_FIELDS}


def create_collection(
    client: QdrantClient,
    name: str,
    dimension: int,
    *,
    metadata: dict[str, Any] | None = None,
    recreate: bool = False,
) -> None:
    """Create the collection with a cosine ``dense`` vector, an IDF ``bm25`` sparse vector
    and the payload indexes.

    Raises:
        ValueError: If the collection exists and ``recreate`` is False.
    """
    if client.collection_exists(name):
        if not recreate:
            raise ValueError(
                f"Collection {name!r} already exists; use --recreate to rebuild it"
            )
        logger.warning("Deleting existing collection %s", name)
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(
                size=dimension, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
        metadata=metadata,
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(
            name, field_name=field, field_schema=schema, wait=True
        )
    logger.info(
        "Created collection %s (dim=%d, %d payload indexes)",
        name,
        dimension,
        len(PAYLOAD_INDEXES),
    )


def upsert_chunks(
    client: QdrantClient,
    name: str,
    chunks: Sequence[dict[str, Any]],
    vectors: np.ndarray,
    batch_size: int = 256,
    *,
    sparse_vectors: Sequence[models.SparseVector] | None = None,
) -> int:
    """Upsert one point per chunk in batches and return the number of points sent.

    Each point gets its ``dense`` vector and, when ``sparse_vectors`` is given, its ``bm25`` vector.

    Raises:
        ValueError: If the chunk, vector and sparse vector counts differ.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    if sparse_vectors is not None and len(sparse_vectors) != len(chunks):
        raise ValueError(
            f"{len(chunks)} chunks but {len(sparse_vectors)} sparse vectors"
        )
    for start in range(0, len(chunks), batch_size):
        batch = range(start, min(start + batch_size, len(chunks)))
        points = [
            models.PointStruct(
                id=point_id(chunks[i]["chunk_id"]),
                vector={
                    DENSE_VECTOR: np.asarray(vectors[i], dtype=np.float32).tolist(),
                    **(
                        {SPARSE_VECTOR: sparse_vectors[i]}
                        if sparse_vectors is not None
                        else {}
                    ),
                },
                payload=build_payload(chunks[i]),
            )
            for i in batch
        ]
        client.upsert(name, points=points, wait=True)
        logger.info("Upserted %d/%d points", start + len(points), len(chunks))
    return len(chunks)


def verify_collection(
    client: QdrantClient,
    name: str,
    chunks: Sequence[dict[str, Any]],
    vectors: np.ndarray,
    *,
    sparse_vectors: Sequence[models.SparseVector] | None = None,
) -> dict[str, int]:
    """Check point counts (total and per document) and one filtered self-search.

    The self-search queries with the first chunk's own vector, filtered to its
    document: the top hit must score ~1.0, which proves vectors, cosine distance
    and payload filtering all work.

    With ``sparse_vectors``, also check that every point has a ``bm25`` vector and that
    the first chunk is in the top 10 of a filtered search with its own sparse vector.

    Raises:
        ValueError: If any check fails.
    """
    total = client.count(name, exact=True).count
    if total != len(chunks):
        raise ValueError(f"{name}: {total} points, expected {len(chunks)}")
    for doc_id, expected in Counter(c["doc_id"] for c in chunks).items():
        got = client.count(
            name, count_filter=field_filter(doc_id=doc_id), exact=True
        ).count
        if got != expected:
            raise ValueError(f"{name}: {got} points for {doc_id}, expected {expected}")

    doc_id = chunks[0]["doc_id"]
    hits = client.query_points(
        name,
        query=np.asarray(vectors[0], dtype=np.float32).tolist(),
        using=DENSE_VECTOR,
        query_filter=field_filter(doc_id=doc_id),
        limit=1,
        with_payload=["doc_id"],
    ).points
    if (
        not hits
        or hits[0].score < SELF_MATCH_MIN_SCORE
        or hits[0].payload["doc_id"] != doc_id
    ):
        raise ValueError(
            f"{name}: filtered self-search failed for {chunks[0]['chunk_id']}"
        )
    if sparse_vectors is not None:
        verify_sparse(client, name, chunks[0], sparse_vectors[0], total)
    return {"points": total, "documents": len({c["doc_id"] for c in chunks})}


def verify_sparse(
    client: QdrantClient,
    name: str,
    chunk: dict[str, Any],
    sparse_vector: models.SparseVector,
    total: int,
) -> None:
    """Check every point has a ``bm25`` vector and ``chunk`` finds itself by BM25.

    Raises:
        ValueError: If either check fails.
    """
    with_sparse = client.count(
        name,
        count_filter=models.Filter(
            must=[models.HasVectorCondition(has_vector=SPARSE_VECTOR)]
        ),
        exact=True,
    ).count
    if with_sparse != total:
        raise ValueError(
            f"{name}: {with_sparse} of {total} points have a {SPARSE_VECTOR} vector"
        )
    hits = client.query_points(
        name,
        query=sparse_vector,
        using=SPARSE_VECTOR,
        query_filter=field_filter(doc_id=chunk["doc_id"]),
        limit=10,
        with_payload=["chunk_id"],
    ).points
    if chunk["chunk_id"] not in {h.payload["chunk_id"] for h in hits}:
        raise ValueError(f"{name}: sparse self-search failed for {chunk['chunk_id']}")


def collection_metadata(client: QdrantClient, name: str) -> dict[str, Any]:
    """Return the metadata stored on a collection (or alias) when it was created."""
    return client.get_collection(name).config.metadata or {}


def alias_target(client: QdrantClient, alias: str) -> str | None:
    """Return the collection ``alias`` points to, or None if the alias does not exist."""
    for a in client.get_aliases().aliases:
        if a.alias_name == alias:
            return a.collection_name
    return None


def switch_alias(client: QdrantClient, alias: str, name: str) -> None:
    """Point ``alias`` at collection ``name`` in one atomic operation."""
    operations: list[Any] = []
    if alias_target(client, alias) is not None:
        operations.append(
            models.DeleteAliasOperation(
                delete_alias=models.DeleteAlias(alias_name=alias)
            )
        )
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=name, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)
    logger.info("Alias %s -> %s", alias, name)
