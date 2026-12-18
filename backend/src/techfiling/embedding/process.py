"""Embed and index a chunk run in one shot: dense vectors, then BM25 + a new Qdrant collection.

1. Dense: embed every chunk, save ``embeddings.npz`` + ``run_manifest.json`` (``dense.py``).
   Skipped when a finished run for the model already exists, unless ``reembed``.
2. Index: BM25 vectors, create + upsert + verify the collection, optionally move the alias
   (``index.py``).

Cheap checks (Qdrant reachable, BM25 model loads, collection name free) run before the
slow dense step, so a bad setup fails in seconds instead of after embedding.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from qdrant_client import QdrantClient

from techfiling.core.config import get_settings
from techfiling.embedding.dense import (
    MANIFEST_FILENAME,
    dense_embed,
    load_chunks,
    model_dir_name,
)
from techfiling.embedding.index import index_run
from techfiling.embedding.sparse import Bm25Encoder, create_sparse_encoder
from techfiling.model_runtime.types import Embedder
from techfiling.vector_store import qdrant as store

logger = logging.getLogger(__name__)


def process_run(
    chunks_dir: Path,
    *,
    client: QdrantClient,
    base_name: str,
    sparse_encoder: Bm25Encoder,
    model_name: str | None = None,
    model: Embedder | None = None,
    device: str | None = None,
    embed_batch_size: int | None = None,
    model_cache_dir: Path | None = None,
    reembed: bool = False,
    recreate: bool = False,
    set_alias: bool = False,
    index_batch_size: int = 256,
) -> str:
    """Dense-embed (if needed) and index one chunk run; return the collection name.

    Args:
        chunks_dir: Chunk run directory with ``*.chunks.jsonl``.
        client: Qdrant client.
        base_name: Collection name prefix; also the alias the API queries.
        sparse_encoder: BM25 encoder (``avg_len`` is refitted on this run by ``index_run``).
        model_name: Dense model; default EMBEDDING_MODEL. Ignored when ``model`` is given.
        model: Pre-built embedder, mainly for tests.
        device, embed_batch_size, model_cache_dir: Passed to the dense step.
        reembed: Re-run the dense step even if a finished run exists.
        recreate: Delete and rebuild the collection if it already exists.
        set_alias: After verification, point the ``base_name`` alias at the new collection.
        index_batch_size: Points per upsert request.

    Raises:
        ValueError: If the run has no chunks, the collection exists without ``recreate``,
            or any dense/index check fails.
    """
    model_name = (
        model.model_name if model else model_name or get_settings().embedding_model
    )
    name = store.collection_name(
        base_name, chunks_dir.name, model_name, sparse_encoder.model_name
    )
    if client.collection_exists(name) and not recreate:
        raise ValueError(
            f"Collection {name!r} already exists; use --recreate to rebuild it"
        )

    run_dir = chunks_dir / model_dir_name(model_name)
    if reembed or not (run_dir / MANIFEST_FILENAME).is_file():
        chunks = load_chunks(chunks_dir)
        if not chunks:
            raise ValueError(f"No *.chunks.jsonl found in {chunks_dir}")
        logger.info("Dense step: embedding %d chunks with %s", len(chunks), model_name)
        dense_embed(
            chunks,
            chunks_dir,
            model_name=model_name,
            device=device,
            batch_size=embed_batch_size,
            model=model,
            model_cache_dir=model_cache_dir,
        )
    else:
        logger.info(
            "Dense step: reusing finished run %s (use --reembed to redo)", run_dir
        )

    logger.info("Index step: BM25 + collection %s", name)
    return index_run(
        chunks_dir,
        client=client,
        model_name=model_name,
        base_name=base_name,
        sparse_encoder=sparse_encoder,
        recreate=recreate,
        set_alias=set_alias,
        batch_size=index_batch_size,
    )


def main() -> None:
    """Run the CLI workflow: dense embed + BM25 + index in one command."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Embed (dense) and index (dense + BM25) a chunk run into Qdrant"
    )
    parser.add_argument(
        "chunks_dir", type=Path, help="e.g. data/chunks/<run_timestamp>"
    )
    parser.add_argument(
        "--model", help="Embedding model (default: EMBEDDING_MODEL setting)"
    )
    parser.add_argument("--device", help="cuda | cpu (default: DEVICE setting)")
    parser.add_argument(
        "--model-cache-dir", type=Path, help="default: MODEL_CACHE_DIR setting"
    )
    parser.add_argument(
        "--embed-batch-size", type=int, help="default: EMBED_BATCH_SIZE setting"
    )
    parser.add_argument("--index-batch-size", type=int, default=256)
    parser.add_argument(
        "--reembed",
        action="store_true",
        help="re-run dense embedding even if a finished run exists",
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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    client = store.get_client(settings)
    try:
        name = process_run(
            args.chunks_dir,
            client=client,
            base_name=settings.qdrant_collection,
            sparse_encoder=create_sparse_encoder(settings),
            model_name=args.model,
            device=args.device,
            embed_batch_size=args.embed_batch_size,
            model_cache_dir=args.model_cache_dir,
            reembed=args.reembed,
            recreate=args.recreate,
            set_alias=args.set_alias,
            index_batch_size=args.index_batch_size,
        )
    finally:
        client.close()
    logger.info("Done: %s", name)


if __name__ == "__main__":
    main()
