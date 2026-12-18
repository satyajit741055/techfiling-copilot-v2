import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from techfiling.embedding.dense import EMBEDDINGS_FILENAME, MANIFEST_FILENAME
from techfiling.embedding.process import process_run
from techfiling.vector_store import qdrant as store

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

NAME = "techfiling_run1_fake_model_Qdrant_bm25"


def make_chunk(doc_id: str, i: int) -> dict:
    ticker, form, year = doc_id.split("_")
    text = f"chunk {i} " + " ".join(["word"] * 20)
    return {
        "chunk_id": f"{doc_id}_c{i:04d}",
        "doc_id": doc_id,
        "ticker": ticker,
        "form": form,
        "fiscal_year": int(year),
        "type": "text",
        "text": text,
        "embed_text": text,
    }


CHUNKS = [
    make_chunk("AAPL_10-K_2021", 0),
    make_chunk("AAPL_10-K_2021", 1),
    make_chunk("MSFT_10-K_2023", 0),
]


class FakeTokenizer:
    model_max_length = 512

    def encode(self, text: str, **_: object) -> list[int]:
        return [0] * len(text.split())


class FakeEmbedder:
    backend = "fake"
    model_name = "fake/model"
    query_prefix = ""
    dimension = 4
    max_seq_length = 512
    tokenizer = FakeTokenizer()

    def __init__(self) -> None:
        self.calls = 0

    def encode_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        self.calls += 1
        return np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1)
        )


class FakeSparseEncoder:
    model_name = "Qdrant/bm25"
    avg_len = 1.0

    def fitted(self, texts: list[str]) -> "FakeSparseEncoder":
        return self

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=[i + 1], values=[1.0])
            for i in range(len(texts))
        ]

    def info(self) -> dict:
        return {"name": self.model_name, "k": 1.2, "b": 0.75, "avg_len": self.avg_len}


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    yield c
    c.close()


@pytest.fixture
def chunks_dir(tmp_path: Path) -> Path:
    d = tmp_path / "run1"
    d.mkdir()
    with (d / "all.chunks.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(c) + "\n" for c in CHUNKS)
    return d


def run(
    chunks_dir: Path, client: QdrantClient, embedder: FakeEmbedder, **kwargs
) -> str:
    return process_run(
        chunks_dir,
        client=client,
        base_name="techfiling",
        sparse_encoder=FakeSparseEncoder(),
        model=embedder,
        embed_batch_size=2,
        **kwargs,
    )


def test_one_shot_embeds_indexes_dense_and_bm25_and_sets_alias(
    chunks_dir: Path, client: QdrantClient
) -> None:
    embedder = FakeEmbedder()

    name = run(chunks_dir, client, embedder, set_alias=True)

    assert name == NAME
    assert embedder.calls > 0
    assert (chunks_dir / "fake__model" / EMBEDDINGS_FILENAME).is_file()
    has_bm25 = models.Filter(
        must=[models.HasVectorCondition(has_vector=store.SPARSE_VECTOR)]
    )
    assert client.count(name, count_filter=has_bm25).count == 3
    assert store.alias_target(client, "techfiling") == name


def test_reuses_finished_dense_run(chunks_dir: Path, client: QdrantClient) -> None:
    run(chunks_dir, client, FakeEmbedder())
    second = FakeEmbedder()

    run(chunks_dir, client, second, recreate=True)

    assert second.calls == 0


def test_reembed_forces_dense_step(chunks_dir: Path, client: QdrantClient) -> None:
    run(chunks_dir, client, FakeEmbedder())
    second = FakeEmbedder()

    run(chunks_dir, client, second, recreate=True, reembed=True)

    assert second.calls > 0


def test_existing_collection_fails_before_embedding(
    chunks_dir: Path, client: QdrantClient
) -> None:
    run(chunks_dir, client, FakeEmbedder())
    (chunks_dir / "fake__model" / MANIFEST_FILENAME).unlink()
    second = FakeEmbedder()

    with pytest.raises(ValueError, match="already exists"):
        run(chunks_dir, client, second)
    assert second.calls == 0


def test_empty_run_is_rejected(tmp_path: Path, client: QdrantClient) -> None:
    empty = tmp_path / "run1"
    empty.mkdir()

    with pytest.raises(ValueError, match="No \\*.chunks.jsonl"):
        run(empty, client, FakeEmbedder())
