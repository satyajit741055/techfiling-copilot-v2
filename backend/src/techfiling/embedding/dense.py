"""Embed a chunk run and save its vectors and run manifest for the indexing step."""

from __future__ import annotations

import argparse
import io
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from techfiling.core.config import REPO_ROOT, get_settings
from techfiling.core.files import write_atomic
from techfiling.ingestion.chunker import MAX_CHARS, MIN_CHARS, TABLE_MAX_CHARS
from techfiling.model_runtime.factory import create_embedder
from techfiling.model_runtime.types import Embedder

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "run_manifest.json"
EMBEDDINGS_FILENAME = "embeddings.npz"
TOKEN_UTILIZATION = 0.94


def token_limits(model: Embedder) -> dict:
    """Return model, tokenizer, effective, and recommended token limits."""
    tokenizer_max = int(model.tokenizer.model_max_length)
    effective = int(min(model.max_seq_length, tokenizer_max))
    return {
        "model_max_tokens": int(model.max_seq_length),
        "tokenizer_max_tokens": tokenizer_max,
        "effective_max_tokens": effective,
        "recommended_token_limit": int(effective * TOKEN_UTILIZATION),
    }


def count_tokens(model: Embedder, chunks: list[dict]) -> list[int]:
    """Count untruncated tokens in each chunk's embedding text."""
    return [
        len(
            model.tokenizer.encode(
                c["embed_text"], add_special_tokens=True, truncation=False
            )
        )
        for c in chunks
    ]


def validate_token_budget(
    chunks: list[dict], token_counts: list[int], limit: int
) -> None:
    """Ensure no chunk's embedding text exceeds the model token limit.

    Args:
        chunks: Ordered chunk dictionaries being validated.
        token_counts: Token count corresponding to each chunk.
        limit: Maximum permitted token count per chunk.

    Raises:
        ValueError: If one or more chunks exceed ``limit``.
    """
    oversized = [
        {"chunk_id": c["chunk_id"], "tokens": n}
        for c, n in zip(chunks, token_counts, strict=True)
        if n > limit
    ]
    if oversized:
        raise ValueError(
            f"{len(oversized)} chunks exceed the {limit}-token model limit: {oversized[:10]}"
        )


def token_summary(values: list[int]) -> dict:
    """Calculate descriptive statistics for a sequence of token counts."""
    a = np.asarray(values, dtype=np.float64)
    p25, p50, p75 = np.percentile(a, [25, 50, 75])
    return {
        "count": int(a.size),
        "mean": round(float(a.mean()), 2),
        "std": round(float(a.std()), 2),
        "min": int(a.min()),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "max": int(a.max()),
    }


def embed_chunks(
    model: Embedder, chunks: list[dict], batch_size: int = 64
) -> np.ndarray:
    """Encode chunk text as normalized float32 embedding vectors.

    Args:
        model: Initialized embedder.
        chunks: Chunk dictionaries containing ``embed_text``.
        batch_size: Number of texts encoded per inference batch.

    Returns:
        A two-dimensional array with one embedding row per chunk.
    """
    return model.encode_documents(
        [c["embed_text"] for c in chunks], batch_size=batch_size
    )


def chunk_summary(
    chunks: list[dict], token_counts: list[int], limits: dict, min_chars: int
) -> dict:
    """Summarize chunk types, sizes, and token-limit utilization.

    Args:
        chunks: Chunk dictionaries included in the summary.
        token_counts: Token count corresponding to each chunk.
        limits: Token-limit metadata returned by :func:`token_limits`.
        min_chars: Character threshold used to classify tiny chunks.

    Returns:
        Aggregate chunk counts and token statistics.
    """
    types = Counter(c["type"] for c in chunks).most_common()
    return {
        "chunks": len(chunks),
        "chunks_by_type": dict(types),
        "tiny_chunks": sum(len(c["text"].strip()) < min_chars for c in chunks),
        "over_recommended_limit": sum(
            n > limits["recommended_token_limit"] for n in token_counts
        ),
        "over_model_limit": sum(
            n > limits["effective_max_tokens"] for n in token_counts
        ),
        "token_statistics": token_summary(token_counts),
    }


def build_manifest(
    chunks: list[dict],
    token_counts: list[int],
    model: Embedder,
    model_name: str,
    chunk_run: str,
    embedded_at: str,
    output_directory: str,
    chunking_config: dict,
) -> dict:
    """Build run-level and per-document embedding metadata.

    Args:
        chunks: All chunks included in the embedding run.
        token_counts: Token count corresponding to each chunk.
        model: Model used to create the embeddings.
        model_name: Model identifier recorded in the manifest.
        chunk_run: Name of the chunk run that was embedded.
        embedded_at: ISO timestamp of this embedding run.
        output_directory: Output location recorded in the manifest.
        chunking_config: Character limits used to generate the chunks.

    Returns:
        A serializable manifest containing model and chunk statistics.
    """
    limits = token_limits(model)
    min_chars = chunking_config["min_chars"]
    first_chunks: dict[str, dict] = {}
    for c in chunks:
        first_chunks.setdefault(c["doc_id"], c)
    tickers = Counter(c["ticker"] for c in first_chunks.values())
    fiscal_years = sorted({c["fiscal_year"] for c in first_chunks.values()})

    manifest: dict[str, Any] = {
        "chunk_run": chunk_run,
        "embedded_at": embedded_at,
        "output_directory": output_directory,
        "chunking_config": chunking_config,
        "embedding_model": {
            "name": model_name,
            "backend": model.backend,
            "dimension": int(model.dimension),
            "normalized": True,
            "query_prefix": model.query_prefix,
            **limits,
        },
        "corpus": {
            "document_count": len(first_chunks),
            "tickers": sorted(tickers),
            "fiscal_year_start": fiscal_years[0] if fiscal_years else None,
            "fiscal_year_end": fiscal_years[-1] if fiscal_years else None,
            "filings_per_ticker": dict(sorted(tickers.items())),
        },
        "overall": chunk_summary(chunks, token_counts, limits, min_chars),
        "documents": {
            doc_id: {
                "ticker": first["ticker"],
                "fiscal_year": first["fiscal_year"],
                **chunk_summary(
                    [c for c in chunks if c["doc_id"] == doc_id],
                    [
                        n
                        for c, n in zip(chunks, token_counts, strict=True)
                        if c["doc_id"] == doc_id
                    ],
                    limits,
                    min_chars,
                ),
            }
            for doc_id, first in first_chunks.items()
        },
    }
    return manifest


def model_dir_name(model_name: str) -> str:
    """Return a folder name for a model id (``BAAI/bge-base`` -> ``BAAI__bge-base``)."""
    return model_name.replace("/", "__")


def save_embeddings(path: Path, embeddings: np.ndarray, chunk_ids: list[str]) -> None:
    """Atomically save vectors and their chunk ids together in one ``.npz`` file."""
    if len(embeddings) != len(chunk_ids):
        raise ValueError(f"{len(embeddings)} vectors but {len(chunk_ids)} chunk ids")
    buffer = io.BytesIO()
    np.savez(buffer, embeddings=embeddings, chunk_ids=np.array(chunk_ids))
    write_atomic(path, buffer.getvalue())


def load_embeddings(path: Path) -> tuple[np.ndarray, list[str]]:
    """Load vectors and chunk ids saved by :func:`save_embeddings`.

    Raises:
        ValueError: If the counts differ or a chunk id appears twice.
    """
    with np.load(path) as data:
        embeddings = data["embeddings"]
        chunk_ids = [str(i) for i in data["chunk_ids"]]
    if len(embeddings) != len(chunk_ids):
        raise ValueError(f"{path}: {len(embeddings)} vectors but {len(chunk_ids)} ids")
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError(f"{path}: duplicate chunk ids")
    return embeddings, chunk_ids


def dense_embed(
    chunks: list[dict],
    chunks_dir: Path,
    model_name: str | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    chunking_config: dict | None = None,
    model: Embedder | None = None,
    model_cache_dir: Path | None = None,
) -> tuple[np.ndarray, dict]:
    """Validate, embed, and persist chunks with their run manifest.

    Args:
        chunks: Chunk dictionaries containing text and source metadata.
        chunks_dir: Chunk run directory. Output goes to
            ``<chunks_dir>/<model_dir_name(model)>/``.
        model_name: Hugging Face model name or local model path. If None, uses
            EMBEDDING_MODEL from settings.
        device: Explicit inference device, or ``None`` to use the DEVICE setting.
        batch_size: Number of chunks encoded per inference batch. If None, uses
            EMBED_BATCH_SIZE from settings.
        chunking_config: Chunk-size settings to record in the manifest.
        model: Optional pre-built embedder, primarily for reuse or testing.
        model_cache_dir: Directory used to cache model files when loading. If
            None, uses MODEL_CACHE_DIR from settings.

    Returns:
        A tuple containing the embedding matrix and manifest dictionary.

    Raises:
        ValueError: If any chunk exceeds the model's effective token limit.
    """
    chunking_config = chunking_config or {
        "max_chars": MAX_CHARS,
        "min_chars": MIN_CHARS,
        "table_max_chars": TABLE_MAX_CHARS,
    }
    batch_size = batch_size or get_settings().embed_batch_size
    model = model or create_embedder(
        model_name, device=device, cache_dir=model_cache_dir
    )
    limits = token_limits(model)
    token_counts = count_tokens(model, chunks)
    validate_token_budget(chunks, token_counts, limits["effective_max_tokens"])

    embeddings = embed_chunks(model, chunks, batch_size)
    out_dir = chunks_dir / model_dir_name(model.model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        output_directory = str(out_dir.resolve().relative_to(REPO_ROOT))
    except ValueError:
        output_directory = str(out_dir.resolve())

    manifest = build_manifest(
        chunks,
        token_counts,
        model,
        model.model_name,
        chunk_run=chunks_dir.name,
        embedded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        output_directory=output_directory,
        chunking_config=chunking_config,
    )

    save_embeddings(
        out_dir / EMBEDDINGS_FILENAME, embeddings, [c["chunk_id"] for c in chunks]
    )
    write_atomic(
        out_dir / MANIFEST_FILENAME,
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        ),
    )
    return embeddings, manifest


def load_chunks(chunks_dir: Path) -> list[dict]:
    """Load all chunk JSON Lines files from a directory in filename order."""
    chunks: list[dict] = []
    for path in sorted(chunks_dir.glob("*.chunks.jsonl")):
        with path.open(encoding="utf-8") as fh:
            chunks.extend(json.loads(line) for line in fh if line.strip())
    return chunks


def main() -> None:
    """Run the CLI workflow for dense embedding."""
    parser = argparse.ArgumentParser(
        description="Embed an existing directory of *.chunks.jsonl"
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
        "--batch-size", type=int, help="default: EMBED_BATCH_SIZE setting"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    chunks = load_chunks(args.chunks_dir)
    if not chunks:
        raise SystemExit(f"No *.chunks.jsonl found in {args.chunks_dir}")

    embeddings, manifest = dense_embed(
        chunks,
        args.chunks_dir,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        model_cache_dir=args.model_cache_dir,
    )

    logger.info(
        "Embeddings shape: %s -> %s", embeddings.shape, manifest["output_directory"]
    )


if __name__ == "__main__":
    main()
