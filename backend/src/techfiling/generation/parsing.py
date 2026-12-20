"""Raw LLM text -> ``LLMAnswer``, with one repair retry.

Parsing checks the shape only (valid JSON, the right fields and types). Whether the citations and
numbers are backed by the sources is the validator's job. A failure is classified, so the eval can
count each kind: ``empty``, ``truncated`` (hit the token limit), ``invalid_json``, ``invalid_shape``.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from techfiling.model_runtime.types import LLM, ChatMessage, LLMResponse

from .models import LLMAnswer

logger = logging.getLogger(__name__)

ParseErrorKind = Literal["empty", "truncated", "invalid_json", "invalid_shape"]

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class ParseError(ValueError):
    """The LLM text could not be turned into an ``LLMAnswer``."""

    def __init__(self, kind: ParseErrorKind, detail: str) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


def extract_json(text: str) -> str:
    """Strip a Markdown code fence and any prose around the outermost ``{...}``."""
    text = text.strip()
    if match := _FENCE.match(text):
        text = match.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def _summarise(error: ValidationError, limit: int = 5) -> str:
    """Short, model-readable list of what is wrong, e.g. ``status: Input should be ...``."""
    parts = [
        f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}"
        for e in error.errors()[:limit]
    ]
    return "; ".join(parts)


def parse_answer(text: str, finish_reason: str | None = None) -> LLMAnswer:
    """Parse ``text`` into an ``LLMAnswer``.

    Raises:
        ParseError: With the failure kind; ``truncated`` when the output hit the token limit.
    """
    if not text.strip():
        raise ParseError("empty", f"no text (finish_reason={finish_reason})")
    try:
        return LLMAnswer.model_validate_json(extract_json(text))
    except ValidationError as e:
        if finish_reason == "length":
            raise ParseError("truncated", "the reply hit the output token limit") from e
        kind: ParseErrorKind = (
            "invalid_json"
            if any(err["type"] == "json_invalid" for err in e.errors())
            else "invalid_shape"
        )
        raise ParseError(kind, _summarise(e)) from e


def repair_instruction(error: ParseError) -> str:
    """The follow-up user message after an unusable reply."""
    problem = (
        "it was cut off at the token limit; keep the answer shorter"
        if error.kind == "truncated"
        else error.detail
    )
    keys = ", ".join(LLMAnswer.model_fields)
    return (
        f"Your previous reply could not be used ({problem}). "
        f"Reply again with only the JSON object, with the keys {keys} in that order."
    )


@dataclass(frozen=True)
class AnswerAttempt:
    """Outcome of asking for an answer: every response (for tokens/latency) and every failure."""

    answer: LLMAnswer | None
    responses: list[LLMResponse]
    errors: list[ParseError]


def request_answer(
    llm: LLM, messages: Sequence[ChatMessage], *, max_repairs: int = 1
) -> AnswerAttempt:
    """Call ``llm`` with the ``LLMAnswer`` schema; on a parse failure, show it the error and retry.

    ``LLMError`` (backend failure) is not caught: it is an outage, not bad output.
    """
    schema = LLMAnswer.model_json_schema()
    messages = list(messages)
    responses: list[LLMResponse] = []
    errors: list[ParseError] = []
    for _ in range(max_repairs + 1):
        response = llm.complete(messages, json_schema=schema)
        responses.append(response)
        try:
            return AnswerAttempt(
                parse_answer(response.text, response.finish_reason), responses, errors
            )
        except ParseError as e:
            errors.append(e)
            logger.warning("Unusable LLM reply (%s) from %s", e, response.model)
            messages += [
                ChatMessage(role="assistant", content=response.text),
                ChatMessage(role="user", content=repair_instruction(e)),
            ]
    return AnswerAttempt(None, responses, errors)
