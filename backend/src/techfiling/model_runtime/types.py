"""Backend-agnostic interfaces for embedding, reranking and chat (LLM) models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return float32 row vectors scaled to unit L2 norm."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class Embedder(Protocol):
    """Produces normalized float32 embeddings for queries and documents."""

    backend: str
    model_name: str
    query_prefix: str

    @property
    def dimension(self) -> int: ...

    @property
    def tokenizer(self) -> Any: ...

    @property
    def max_seq_length(self) -> int: ...

    def encode_query(self, query: str) -> np.ndarray: ...

    def encode_documents(
        self, texts: Sequence[str], batch_size: int = 64
    ) -> np.ndarray: ...


class Reranker(Protocol):
    """Scores query-document pairs; higher means more relevant."""

    backend: str
    model_name: str

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray: ...


class ChatMessage(BaseModel):
    """One message in a chat request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """What every LLM backend returns: the raw text plus what observability and cost need.

    ``model`` is the name the backend reports (e.g. a dated snapshot), not the configured alias.
    ``finish_reason`` is ``"length"`` when the output hit the token limit (JSON is then truncated).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    provider: str
    model: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    finish_reason: str | None = None


class LLMError(RuntimeError):
    """The backend could not produce a response (unreachable, unknown model, HTTP error)."""


class LLM(Protocol):
    """A chat model. Backends differ in transport and errors, never in this interface."""

    provider: str
    model_name: str

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Return one completion. With ``json_schema``, the backend constrains output to it.

        Raises:
            LLMError: If the backend fails. Invalid JSON in ``text`` is not an error here.
        """
        ...
