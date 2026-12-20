"""Select embedding, reranking and LLM backends from settings.

This is the only place that decides *where* a model runs. Callers ask for an
embedder, reranker or LLM and receive an object implementing the shared interface.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from techfiling.core.config import LLMProvider, Settings, get_settings

from .huggingface_api import (
    HuggingFaceApiEmbedder,
    HuggingFaceApiLLM,
    HuggingFaceApiReranker,
)
from .llm_ollama import OllamaLLM
from .llm_openai import OpenAILLM
from .local import LocalEmbedder, LocalReranker
from .types import LLM, Embedder, Reranker

logger = logging.getLogger(__name__)


def _secret(value: SecretStr | None) -> str | None:
    """Unwrap a secret; an empty value (``KEY=`` in .env) counts as missing."""
    return (value.get_secret_value() or None) if value else None


def _huggingface_api_key(settings: Settings) -> str | None:
    return _secret(settings.huggingface_api_key)


def _local_device(device: str | None, settings: Settings) -> str:
    device = device or settings.effective_device
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"DEVICE={device} requested but CUDA is not available")
    return device


def create_embedder(
    model_name: str | None = None,
    *,
    mode: str | None = None,
    device: str | None = None,
    cache_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> Embedder:
    """Return the embedder for ``mode`` (default: the configured embedding mode)."""
    settings = settings or get_settings()
    mode = mode or settings.effective_embedding_mode
    model_name = model_name or settings.embedding_model
    cache_dir = cache_dir or settings.model_cache_dir
    if mode == "local":
        return LocalEmbedder(
            model_name, device=_local_device(device, settings), cache_dir=cache_dir
        )
    if mode == "huggingface_api":
        return HuggingFaceApiEmbedder(
            model_name,
            api_key=_huggingface_api_key(settings),
            provider=settings.huggingface_embedding_provider,
            timeout=settings.huggingface_timeout,
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unknown embedding execution mode: {mode}")


def create_reranker(
    model_name: str | None = None,
    *,
    mode: str | None = None,
    device: str | None = None,
    cache_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> Reranker:
    """Return the reranker for ``mode`` (default: the configured reranker mode)."""
    settings = settings or get_settings()
    mode = mode or settings.effective_reranker_mode
    model_name = model_name or settings.reranker_model
    if mode == "local":
        return LocalReranker(
            model_name,
            device=_local_device(device, settings),
            cache_dir=cache_dir or settings.model_cache_dir,
        )
    if mode == "huggingface_api":
        return HuggingFaceApiReranker(
            model_name,
            api_key=_huggingface_api_key(settings),
            url=settings.huggingface_reranker_url,
            timeout=settings.huggingface_timeout,
        )
    raise ValueError(f"Unknown reranker execution mode: {mode}")


def create_llm(
    model_name: str | None = None,
    *,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> LLM:
    """Return the chat model for ``provider`` (default: the configured LLM provider)."""
    settings = settings or get_settings()
    provider = provider or settings.llm_provider
    model_name = model_name or settings.llm_model
    if provider == "ollama":
        return OllamaLLM(
            model_name,
            base_url=settings.ollama_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            num_ctx=settings.ollama_num_ctx,
            timeout=settings.llm_timeout,
            structured_output=settings.ollama_structured_output,
        )
    if provider == "openai":
        api_key = _secret(settings.openai_api_key)
        if api_key is None:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAILLM(
            model_name,
            api_key=api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries,
        )
    if provider == "huggingface":
        return HuggingFaceApiLLM(
            model_name,
            api_key=_huggingface_api_key(settings),
            inference_provider=settings.huggingface_llm_provider,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )
    raise ValueError(f"Unknown LLM provider: {provider}")


def check_index_compatibility(
    manifest: dict[str, Any], embedder: Embedder, stored_dimension: int
) -> None:
    """Ensure the active embedder can query embeddings stored for a chunk run.

    Raises:
        ValueError: If the model or vector dimension differs from the stored index.
    """
    indexed = manifest.get("embedding_model", {})
    if indexed.get("name") and indexed["name"] != embedder.model_name:
        raise ValueError(
            f"Index was built with {indexed['name']!r} but the active embedder is "
            f"{embedder.model_name!r}; re-embed the chunk run or change EMBEDDING_MODEL"
        )
    if embedder.dimension != stored_dimension:
        raise ValueError(
            f"Embedder dimension {embedder.dimension} differs from stored embeddings "
            f"dimension {stored_dimension}"
        )
    indexed_backend = indexed.get("backend", "local")
    if indexed_backend != embedder.backend:
        message = (
            f"Index was embedded with the {indexed_backend!r} backend but queries use "
            f"{embedder.backend!r}; same model, but re-embedding is recommended for exact parity"
        )
        logger.warning(message)
