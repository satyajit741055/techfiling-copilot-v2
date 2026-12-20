"""Ollama chat backend, used for local development."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal

import httpx

from .types import ChatMessage, LLMError, LLMResponse

OllamaStructuredOutput = Literal["json", "schema"]


class OllamaLLM:
    """Calls Ollama's ``/api/chat`` (non-streaming). One instance reuses one HTTP connection pool.

    When a JSON schema is requested, ``structured_output`` picks how it is enforced:
        json: ``format="json"`` (valid JSON, any shape); the prompt must describe the fields in
            order and the caller validates the shape. Keeps the field order the prompt asks for.
        schema: ``format=<schema>`` (shape enforced by grammar). Ollama writes the keys in
            alphabetical order, not schema order.
    """

    provider = "ollama"

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        num_ctx: int = 8192,
        timeout: float = 300.0,
        structured_output: OllamaStructuredOutput = "json",
        client: httpx.Client | None = None,
    ) -> None:
        self.model_name = model_name
        self.structured_output = structured_output
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # num_ctx must be set explicitly: Ollama's default is small, and it truncates longer
        # prompts without an error.
        self.options = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
        }
        self.client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            "options": self.options,
        }
        if json_schema is not None:
            body["format"] = (
                json_schema if self.structured_output == "schema" else "json"
            )

        start = time.perf_counter()
        try:
            response = self.client.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.ConnectError as e:
            raise LLMError(
                f"Ollama is not reachable at {self.base_url}; is it running (`ollama serve`)?"
            ) from e
        except httpx.TimeoutException as e:
            raise LLMError(
                f"Ollama did not answer within {self.timeout}s (model {self.model_name!r})"
            ) from e
        except httpx.HTTPStatusError as e:
            raise LLMError(
                f"Ollama returned HTTP {e.response.status_code} for model "
                f"{self.model_name!r}: {e.response.text[:300]}"
            ) from e
        latency_ms = (time.perf_counter() - start) * 1000

        data = response.json()
        return LLMResponse(
            text=data["message"]["content"],
            provider=self.provider,
            model=data.get("model", self.model_name),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_ms=latency_ms,
            finish_reason=data.get("done_reason"),
        )
