import json
from pathlib import Path

import numpy as np
import pytest

from techfiling.embedding.dense import (
    EMBEDDINGS_FILENAME,
    MANIFEST_FILENAME,
    build_manifest,
    dense_embed,
    load_embeddings,
    save_embeddings,
    validate_token_budget,
)


class FakeTokenizer:
    model_max_length = 512

    def encode(self, text: str, **_: object) -> list[int]:
        return [0] * len(text.split())


class FakeEmbedder:
    backend = "fake"
    model_name = "fake/model"
    query_prefix = "q: "
    dimension = 4
    max_seq_length = 512
    tokenizer = FakeTokenizer()

    def encode_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1)
        )


def make_chunk(doc_id: str, i: int, words: int = 50) -> dict:
    ticker, _, year = doc_id.split("_")
    text = " ".join(["word"] * words)
    return {
        "chunk_id": f"{doc_id}_c{i:04d}",
        "doc_id": doc_id,
        "ticker": ticker,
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


def test_token_budget_reports_oversized_chunk_ids() -> None:
    with pytest.raises(ValueError, match="AAPL_10-K_2021_c0001"):
        validate_token_budget(CHUNKS[:2], [100, 600], limit=512)


def test_token_budget_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        validate_token_budget(CHUNKS, [100], limit=512)


def test_manifest_takes_corpus_and_documents_from_chunks() -> None:
    manifest = build_manifest(
        CHUNKS,
        [50, 50, 50],
        FakeEmbedder(),
        "fake/model",
        chunk_run="run1",
        embedded_at="2026-01-01T00:00:00+00:00",
        output_directory="data/chunks/run1",
        chunking_config={"min_chars": 10},
    )

    assert manifest["embedding_model"]["name"] == "fake/model"
    assert manifest["corpus"]["filings_per_ticker"] == {"AAPL": 1, "MSFT": 1}
    assert manifest["corpus"]["fiscal_year_start"] == 2021
    assert manifest["documents"]["AAPL_10-K_2021"]["chunks"] == 2
    assert manifest["documents"]["MSFT_10-K_2023"]["ticker"] == "MSFT"


def test_dense_embed_saves_vectors_with_ids_under_model_folder(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "2026-01-01_00-00-00"

    embeddings, manifest = dense_embed(
        CHUNKS, chunks_dir, batch_size=2, model=FakeEmbedder()
    )

    out_dir = chunks_dir / "fake__model"
    saved, chunk_ids = load_embeddings(out_dir / EMBEDDINGS_FILENAME)
    assert np.array_equal(saved, embeddings)
    assert chunk_ids == [c["chunk_id"] for c in CHUNKS]
    assert manifest["chunk_run"] == "2026-01-01_00-00-00"
    on_disk = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert not list(out_dir.glob("*.part"))


def test_save_embeddings_rejects_count_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="2 vectors but 1 chunk ids"):
        save_embeddings(tmp_path / "e.npz", np.zeros((2, 4), np.float32), ["a"])


def test_load_embeddings_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "e.npz"
    save_embeddings(path, np.zeros((2, 4), np.float32), ["a", "a"])

    with pytest.raises(ValueError, match="duplicate chunk ids"):
        load_embeddings(path)
