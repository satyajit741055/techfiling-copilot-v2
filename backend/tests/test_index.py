import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from techfiling.embedding.dense import (
    EMBEDDINGS_FILENAME,
    MANIFEST_FILENAME,
    save_embeddings,
)
from techfiling.embedding.index import index_run, match_chunks
from techfiling.vector_store import qdrant as store

MODEL = "org/model-v1.5"
CHUNKS = [
    {
        "chunk_id": f"AAPL_10-K_2024_c{i:04d}",
        "doc_id": "AAPL_10-K_2024",
        "ticker": "AAPL",
        "fiscal_year": 2024,
        "type": "text",
        "text": f"text {i}",
        "embed_text": f"crumb text {i}",
    }
    for i in range(3)
]
NAME = "techfiling_run1_org_model-v1_5_Qdrant_bm25"


class FakeSparseEncoder:
    """One term per chunk number; ``fitted`` records the texts and sets avg_len."""

    model_name = "Qdrant/bm25"

    def __init__(self, avg_len: float = 256.0) -> None:
        self.avg_len = avg_len
        self.fitted_on: list[str] = []

    def fitted(self, texts: list[str]) -> "FakeSparseEncoder":
        fitted = FakeSparseEncoder(avg_len=3.0)
        fitted.fitted_on = list(texts)
        return fitted

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=[int(t[-1]) + 1], values=[1.0]) for t in texts
        ]

    def info(self) -> dict:
        return {"name": self.model_name, "k": 1.2, "b": 0.75, "avg_len": self.avg_len}


def run_index(chunks_dir: Path, client: QdrantClient, **kwargs) -> str:
    return index_run(
        chunks_dir,
        client=client,
        model_name=MODEL,
        base_name="techfiling",
        sparse_encoder=FakeSparseEncoder(),
        **kwargs,
    )


def write_run(chunks_dir: Path, ids: list[str], dimension: int = 4) -> None:
    chunks_dir.mkdir(parents=True)
    with (chunks_dir / "AAPL_10-K_2024.chunks.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(c) + "\n" for c in CHUNKS)
    run_dir = chunks_dir / "org__model-v1.5"
    run_dir.mkdir()
    save_embeddings(
        run_dir / EMBEDDINGS_FILENAME, np.eye(len(ids), 4, dtype=np.float32), ids
    )
    manifest = {
        "chunk_run": chunks_dir.name,
        "embedding_model": {"name": MODEL, "backend": "local", "dimension": dimension},
    }
    (run_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")


# Local mode ignores payload indexes (filters still work by scanning); the server honours them.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    yield c
    c.close()


def test_match_chunks_follows_vector_order() -> None:
    ids = [c["chunk_id"] for c in reversed(CHUNKS)]

    assert [c["chunk_id"] for c in match_chunks(CHUNKS, ids)] == ids


def test_match_chunks_rejects_chunk_without_vector() -> None:
    with pytest.raises(ValueError, match="1 chunks have no vector"):
        match_chunks(CHUNKS, [c["chunk_id"] for c in CHUNKS[:2]])


def test_index_run_builds_verifies_and_sets_alias(
    tmp_path: Path, client: QdrantClient
) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS])

    name = run_index(chunks_dir, client, set_alias=True)

    assert name == NAME
    assert client.count(name).count == 3
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    assert aliases == {"techfiling": name}


def test_index_run_stores_bm25_vectors_and_sparse_metadata(
    tmp_path: Path, client: QdrantClient
) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS])

    name = run_index(chunks_dir, client)

    has_bm25 = models.Filter(
        must=[models.HasVectorCondition(has_vector=store.SPARSE_VECTOR)]
    )
    assert client.count(name, count_filter=has_bm25).count == 3
    assert store.collection_metadata(client, name)["sparse_model"] == {
        "name": "Qdrant/bm25",
        "k": 1.2,
        "b": 0.75,
        "avg_len": 3.0,
        "text_field": "embed_text",
    }


def test_index_run_refuses_unfinished_run(tmp_path: Path, client: QdrantClient) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS])
    (chunks_dir / "org__model-v1.5" / MANIFEST_FILENAME).unlink()

    with pytest.raises(FileNotFoundError, match="did not finish"):
        run_index(chunks_dir, client)


def test_index_run_rejects_dimension_mismatch(
    tmp_path: Path, client: QdrantClient
) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS], dimension=768)

    with pytest.raises(ValueError, match="manifest says 768"):
        run_index(chunks_dir, client)


def test_recreate_of_served_collection_restores_alias(
    tmp_path: Path, client: QdrantClient
) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS])
    name = run_index(chunks_dir, client, set_alias=True)

    run_index(chunks_dir, client, recreate=True)

    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    assert aliases == {"techfiling": name}
