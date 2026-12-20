"""Test doubles shared by test modules (import as ``from fakes import FakeLLM``)."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from techfiling.model_runtime.types import ChatMessage, LLMResponse


@dataclass(frozen=True)
class LLMCall:
    messages: list[ChatMessage]
    json_schema: dict[str, Any] | None


class FakeLLM:
    """Scripted LLM: returns the given texts (or raises the given exceptions) in order.

    Records every call in ``calls``. Token counts are word counts, so tests can check totals.
    """

    provider = "fake"

    def __init__(
        self, responses: Iterable[str | Exception], model_name: str = "fake-llm"
    ) -> None:
        self.model_name = model_name
        self.responses = list(responses)
        self.calls: list[LLMCall] = []

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(LLMCall(list(messages), json_schema))
        if not self.responses:
            raise AssertionError(
                f"FakeLLM got call {len(self.calls)} but has no responses left"
            )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            text=item,
            provider=self.provider,
            model=self.model_name,
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=len(item.split()),
            latency_ms=1.0,
            finish_reason="stop",
        )
