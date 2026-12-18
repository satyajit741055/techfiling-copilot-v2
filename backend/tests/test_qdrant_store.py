import uuid
from collections.abc import Iterator

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from techfiling.vector_store import qdrant as store


def chunk(doc_id: str, i: int) -> dict:
    ticker, form, year = doc_id.split("_")
    return {
        "chunk_id": f"{doc_id}_c{i:04d}",
        "doc_id": doc_id,
        "ticker": ticker,
        "form": form,
        "fiscal_year": int(year),
        "section": "Item 7",
        "type": "text",
        "text": f"text {i}",
        "embed_text": f"crumb\n\ntext {i}",
    }


CHUNKS = [
    chunk("AAPL_10-K_2024", 0),
    chunk("AAPL_10-K_2024", 1),
    chunk("MSFT_10-K_2024", 0),
]
VECTORS = np.eye(3, 4, dtype=np.float32)


# Local mode ignores payload indexes (filters still work by scanning); the server honours them.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    yield c
    c.close()


def build(client: QdrantClient, name: str = "test") -> str:
    store.create_collection(
        client, name, 4, metadata={"embedding_model": {"name": "m"}}
    )
    store.upsert_chunks(client, name, CHUNKS, VECTORS, batch_size=2)
    return name


def test_point_id_is_a_stable_uuid_per_chunk() -> None:
    first = store.point_id("AAPL_10-K_2024_c0000")

    assert first == store.point_id("AAPL_10-K_2024_c0000")
    assert first != store.point_id("AAPL_10-K_2024_c0001")
    assert uuid.UUID(first).version == 5


def test_collection_name_replaces_slash_and_dot() -> None:
    name = store.collection_name(
        "techfiling", "2026-12-12_17-06-00", "BAAI/bge-base-en-v1.5"
    )

    assert name == "techfiling_2026-12-12_17-06-00_BAAI_bge-base-en-v1_5"


def test_payload_drops_embed_text_and_requires_filter_fields() -> None:
    assert "embed_text" not in store.build_payload(CHUNKS[0])
    with pytest.raises(ValueError, match="fiscal_year"):
        store.build_payload({**CHUNKS[0], "fiscal_year": None})


def test_existing_collection_fails_unless_recreate(client: QdrantClient) -> None:
    build(client)

    with pytest.raises(ValueError, match="already exists"):
        store.create_collection(client, "test", 4)
    store.create_collection(client, "test", 4, recreate=True)
    assert client.count("test").count == 0


def test_upsert_then_verify_counts_and_self_search(client: QdrantClient) -> None:
    name = build(client)

    assert store.verify_collection(client, name, CHUNKS, VECTORS) == {
        "points": 3,
        "documents": 2,
    }
    assert store.collection_metadata(client, name) == {"embedding_model": {"name": "m"}}


def test_reupsert_updates_instead_of_duplicating(client: QdrantClient) -> None:
    name = build(client)
    store.upsert_chunks(client, name, CHUNKS, VECTORS)

    assert client.count(name).count == 3


def test_verify_fails_when_points_are_missing(client: QdrantClient) -> None:
    store.create_collection(client, "test", 4)
    store.upsert_chunks(client, "test", CHUNKS[:2], VECTORS[:2])

    with pytest.raises(ValueError, match="2 points, expected 3"):
        store.verify_collection(client, "test", CHUNKS, VECTORS)


def test_filter_returns_only_matching_document(client: QdrantClient) -> None:
    name = build(client)

    hits = client.query_points(
        name,
        query=VECTORS[2].tolist(),
        using=store.DENSE_VECTOR,
        query_filter=store.field_filter(ticker="AAPL", fiscal_year=2024),
        limit=10,
    ).points

    assert {h.payload["doc_id"] for h in hits} == {"AAPL_10-K_2024"}


def test_switch_alias_moves_to_new_collection(client: QdrantClient) -> None:
    build(client, "old")
    build(client, "new")

    store.switch_alias(client, "techfiling", "old")
    store.switch_alias(client, "techfiling", "new")

    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    assert aliases == {"techfiling": "new"}


def test_alias_target_is_none_until_set(client: QdrantClient) -> None:
    build(client)

    assert store.alias_target(client, "techfiling") is None
    store.switch_alias(client, "techfiling", "test")
    assert store.alias_target(client, "techfiling") == "test"


SPARSE = [
    models.SparseVector(indices=[1, 2], values=[1.0, 0.5]),
    models.SparseVector(indices=[2, 3], values=[1.0, 1.0]),
    models.SparseVector(indices=[4], values=[1.0]),
]


def test_collection_name_appends_sparse_model() -> None:
    assert (
        store.collection_name(
            "techfiling", "run1", "BAAI/bge-base-en-v1.5", "Qdrant/bm25"
        )
        == "techfiling_run1_BAAI_bge-base-en-v1_5_Qdrant_bm25"
    )


def test_collection_has_idf_sparse_vector(client: QdrantClient) -> None:
    store.create_collection(client, "test", 4)

    sparse = client.get_collection("test").config.params.sparse_vectors
    assert sparse[store.SPARSE_VECTOR].modifier == models.Modifier.IDF


def test_upsert_with_sparse_then_verify(client: QdrantClient) -> None:
    store.create_collection(client, "test", 4)
    store.upsert_chunks(client, "test", CHUNKS, VECTORS, sparse_vectors=SPARSE)

    assert store.verify_collection(
        client, "test", CHUNKS, VECTORS, sparse_vectors=SPARSE
    ) == {"points": 3, "documents": 2}


def test_upsert_rejects_sparse_count_mismatch(client: QdrantClient) -> None:
    store.create_collection(client, "test", 4)

    with pytest.raises(ValueError, match="2 sparse vectors"):
        store.upsert_chunks(client, "test", CHUNKS, VECTORS, sparse_vectors=SPARSE[:2])


def test_verify_fails_when_points_lack_sparse_vectors(client: QdrantClient) -> None:
    name = build(client)

    with pytest.raises(ValueError, match="0 of 3 points have a bm25 vector"):
        store.verify_collection(client, name, CHUNKS, VECTORS, sparse_vectors=SPARSE)
