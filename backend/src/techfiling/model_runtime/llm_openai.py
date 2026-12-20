"""OpenAI chat backend, used for final runs and as the eval judge."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import openai

from .types import ChatMessage, LLMError, LLMResponse


class OpenAILLM:
    """Calls the Chat Completions API. With a schema, uses strict structured outputs.

    The SDK retries connection errors, 429 and 5xx with backoff (``max_retries``), honouring
    ``Retry-After``; ``latency_ms`` includes those retries.
    """

    provider = "openai"

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: openai.OpenAI | None = None,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = client or openai.OpenAI(
            api_key=api_key, timeout=timeout, max_retries=max_retries
        )

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema.get("title", "response"),
                    "schema": json_schema,
                    "strict": True,
                },
            }

        start = time.perf_counter()
        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[m.model_dump() for m in messages],  # type: ignore[misc]
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                **kwargs,
            )
        except openai.APIStatusError as e:
            raise LLMError(
                f"OpenAI returned HTTP {e.status_code} for model {self.model_name!r}: {e.message}"
            ) from e
        except openai.APIConnectionError as e:  # includes APITimeoutError
            raise LLMError(f"OpenAI request failed ({type(e).__name__}): {e}") from e
        latency_ms = (time.perf_counter() - start) * 1000

        choice = completion.choices[0]
        usage = completion.usage
        # A safety refusal comes back as ``refusal`` with no content; the parser then fails on "".
        finish_reason = "refusal" if choice.message.refusal else choice.finish_reason
        return LLMResponse(
            text=choice.message.content or "",
            provider=self.provider,
            model=completion.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )
