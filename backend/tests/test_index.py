import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from techfiling.embedding.dense import (
    EMBEDDINGS_FILENAME,
    MANIFEST_FILENAME,
    save_embeddings,
)
from techfiling.embedding.index import index_run, match_chunks

MODEL = "org/model-v1.5"
CHUNKS = [
    {
        "chunk_id": f"AAPL_10-K_2024_c{i:04d}",
        "doc_id": "AAPL_10-K_2024",
        "ticker": "AAPL",
        "fiscal_year": 2024,
        "type": "text",
        "text": f"text {i}",
    }
    for i in range(3)
]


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

    name = index_run(
        chunks_dir,
        client=client,
        model_name=MODEL,
        base_name="techfiling",
        set_alias=True,
    )

    assert name == "techfiling_run1_org_model-v1_5"
    assert client.count(name).count == 3
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    assert aliases == {"techfiling": name}


def test_index_run_refuses_unfinished_run(tmp_path: Path, client: QdrantClient) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS])
    (chunks_dir / "org__model-v1.5" / MANIFEST_FILENAME).unlink()

    with pytest.raises(FileNotFoundError, match="did not finish"):
        index_run(chunks_dir, client=client, model_name=MODEL, base_name="techfiling")


def test_index_run_rejects_dimension_mismatch(
    tmp_path: Path, client: QdrantClient
) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS], dimension=768)

    with pytest.raises(ValueError, match="manifest says 768"):
        index_run(chunks_dir, client=client, model_name=MODEL, base_name="techfiling")


def test_recreate_of_served_collection_restores_alias(
    tmp_path: Path, client: QdrantClient
) -> None:
    chunks_dir = tmp_path / "run1"
    write_run(chunks_dir, [c["chunk_id"] for c in CHUNKS])
    name = index_run(
        chunks_dir,
        client=client,
        model_name=MODEL,
        base_name="techfiling",
        set_alias=True,
    )

    index_run(
        chunks_dir,
        client=client,
        model_name=MODEL,
        base_name="techfiling",
        recreate=True,
    )

    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    assert aliases == {"techfiling": name}
