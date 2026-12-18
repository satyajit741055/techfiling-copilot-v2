"""Load a saved embedding run into a new Qdrant collection, adding BM25 sparse vectors.

No dense model is needed: dense vectors come from the saved run. BM25 is computed here
(cheap, CPU, deterministic).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from techfiling.core.config import get_settings
from techfiling.embedding.dense import (
    EMBEDDINGS_FILENAME,
    MANIFEST_FILENAME,
    load_chunks,
    load_embeddings,
    model_dir_name,
)
from techfiling.embedding.sparse import Bm25Encoder, create_sparse_encoder
from techfiling.vector_store import qdrant as store

logger = logging.getLogger(__name__)

SPARSE_TEXT_FIELD = "embed_text"


def load_manifest(run_dir: Path) -> dict[str, Any]:
    """Read the embed run manifest; it is written last, so it marks a finished run.

    Raises:
        FileNotFoundError: If the run is missing or did not finish.
    """
    path = run_dir / MANIFEST_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; the embed run is missing or did not finish"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def match_chunks(chunks: list[dict], chunk_ids: list[str]) -> list[dict]:
    """Return the chunks in the same order as the saved vectors.

    Raises:
        ValueError: If a chunk_id is duplicated, or the chunk files and the
            saved vectors do not contain exactly the same ids.
    """
    by_id = {c["chunk_id"]: c for c in chunks}
    if len(by_id) != len(chunks):
        raise ValueError("Duplicate chunk_id in the chunk files")
    missing = [i for i in chunk_ids if i not in by_id]
    extra = sorted(by_id.keys() - set(chunk_ids))
    if missing or extra:
        raise ValueError(
            f"Chunk files and saved vectors differ: {len(missing)} vectors have no chunk "
            f"(e.g. {missing[:3]}), {len(extra)} chunks have no vector (e.g. {extra[:3]}); "
            "re-run the embedding step"
        )
    return [by_id[i] for i in chunk_ids]


def index_run(
    chunks_dir: Path,
    *,
    client: QdrantClient,
    model_name: str,
    base_name: str,
    sparse_encoder: Bm25Encoder,
    recreate: bool = False,
    set_alias: bool = False,
    batch_size: int = 256,
) -> str:
    """Index one embed run into ``<base_name>_<chunk_run>_<model>_<sparse_model>`` and return its name.

    Args:
        chunks_dir: Chunk run directory that contains the model's embed run folder.
        client: Qdrant client (a server, or ``QdrantClient(":memory:")`` in tests).
        model_name: Embedding model whose run folder is indexed.
        base_name: Collection name prefix; also the alias name the API queries.
        sparse_encoder: BM25 encoder. Its ``avg_len`` is refitted on this run's chunks.
        recreate: Delete and rebuild the collection if it already exists.
        set_alias: After verification, point the ``base_name`` alias at the new collection.
            Done anyway when ``recreate`` rebuilds the collection the alias serves.
        batch_size: Points per upsert request.

    Raises:
        FileNotFoundError: If the embed run is missing or unfinished.
        ValueError: If files disagree with each other or verification fails.
    """
    run_dir = chunks_dir / model_dir_name(model_name)
    manifest = load_manifest(run_dir)
    model_info = manifest["embedding_model"]
    if model_info["name"] != model_name:
        raise ValueError(
            f"{run_dir} holds {model_info['name']!r} vectors, not {model_name!r}"
        )

    vectors, chunk_ids = load_embeddings(run_dir / EMBEDDINGS_FILENAME)
    if vectors.shape[1] != model_info["dimension"]:
        raise ValueError(
            f"Vectors have dimension {vectors.shape[1]}, manifest says {model_info['dimension']}"
        )
    chunks = match_chunks(load_chunks(chunks_dir), chunk_ids)
    texts = [c[SPARSE_TEXT_FIELD] for c in chunks]
    sparse_encoder = sparse_encoder.fitted(texts)
    sparse_vectors = sparse_encoder.encode_documents(texts)
    logger.info(
        "BM25: %d sparse vectors (avg_len=%.2f)",
        len(sparse_vectors),
        sparse_encoder.avg_len,
    )

    name = store.collection_name(
        base_name, manifest["chunk_run"], model_name, sparse_encoder.model_name
    )
    # Deleting a collection also deletes its aliases, so --recreate on the served
    # collection must point the alias back once the rebuild is verified.
    served = store.alias_target(client, base_name) == name
    if served and recreate:
        logger.warning(
            "%s is served by alias %s: searches fail until the rebuild is verified",
            name,
            base_name,
        )
    store.create_collection(
        client,
        name,
        int(vectors.shape[1]),
        metadata={
            "chunk_run": manifest["chunk_run"],
            "embedding_model": model_info,
            "sparse_model": {**sparse_encoder.info(), "text_field": SPARSE_TEXT_FIELD},
        },
        recreate=recreate,
    )
    store.upsert_chunks(
        client, name, chunks, vectors, batch_size, sparse_vectors=sparse_vectors
    )
    summary = store.verify_collection(
        client, name, chunks, vectors, sparse_vectors=sparse_vectors
    )
    logger.info(
        "Verified %s: %d points, %d documents",
        name,
        summary["points"],
        summary["documents"],
    )
    if set_alias or served:
        store.switch_alias(client, base_name, name)
    return name


def main() -> None:
    """Run the CLI workflow for indexing an embed run."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Index a saved embedding run into Qdrant"
    )
    parser.add_argument(
        "chunks_dir", type=Path, help="e.g. data/chunks/<run_timestamp>"
    )
    parser.add_argument(
        "--model", help="Embedding model (default: EMBEDDING_MODEL setting)"
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="delete and rebuild the collection if it exists",
    )
    parser.add_argument(
        "--set-alias",
        action="store_true",
        help=f"point the {settings.qdrant_collection!r} alias at the new collection",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    client = store.get_client(settings)
    try:
        name = index_run(
            args.chunks_dir,
            client=client,
            model_name=args.model or settings.embedding_model,
            base_name=settings.qdrant_collection,
            sparse_encoder=create_sparse_encoder(settings),
            recreate=args.recreate,
            set_alias=args.set_alias,
            batch_size=args.batch_size,
        )
    finally:
        client.close()
    logger.info("Done: %s", name)


if __name__ == "__main__":
    main()
