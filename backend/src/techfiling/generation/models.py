"""Data contracts for generation.

``LLMAnswer`` is what the model must return: untrusted input, kept small and flat.
``GenerationResult`` is what code returns to callers after validation: ``Answered`` or ``Refused``.
Only code builds a ``GenerationResult``; the LLM never does.

``LLMAnswer`` field order is generation order: the model picks its sources, then decides whether
it can answer, then works out any arithmetic, then writes the answer. Every field is required and
``calculation`` is nullable, so the schema is valid for OpenAI strict structured outputs. Its
docstring and field descriptions are part of the JSON schema the model reads, so they are written
for the model.
"""

from datetime import date
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
)

from techfiling.retrieval.models import RetrievedChunk

LLMStatus = Literal["answered", "insufficient_context"]
RefusalReason = Literal[
    "no_context", "insufficient_context", "invalid_output", "unverified"
]


class LLMAnswer(BaseModel):
    """Answer to a question about a 10-K filing, using only the numbered sources."""

    # A bare number for ``answer`` (e.g. 191973) becomes a string instead of a parse failure.
    model_config = ConfigDict(extra="forbid", frozen=True, coerce_numbers_to_str=True)

    citations: list[str] = Field(
        description="Ids of the sources the answer uses, e.g. ['S1', 'S3']."
    )
    status: LLMStatus = Field(
        description="'answered' if the sources answer the question, else 'insufficient_context'."
    )
    calculation: str | None = Field(
        description="Arithmetic used to derive a number from the sources, or null."
    )
    answer: str = Field(
        description="The answer as a complete sentence, with units, using only the cited sources. "
        "If insufficient_context, say what is missing."
    )

    @field_validator("answer", mode="before")
    @classmethod
    def _null_refusal_text(cls, value: object, info: ValidationInfo) -> object:
        """A refusal with ``"answer": null`` is still a refusal; the text is never shown."""
        if value is None and info.data.get("status") == "insufficient_context":
            return ""
        return value


class FilingRef(BaseModel):
    """The filing a question was asked about."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ticker: str
    fiscal_year: int
    period_end: date | None = None


class Source(BaseModel):
    """A chunk shown to the user as evidence, mapped back from its prompt alias."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str
    chunk_id: str
    doc_id: str
    ticker: str
    fiscal_year: int
    period_end: date
    section: str
    section_title: str
    breadcrumb: str
    type: Literal["text", "table"]
    element_orders: list[int] = Field(min_length=1)
    table_id: str | None = None
    table_title: str | None = None
    text: str

    @classmethod
    def from_chunk(cls, alias: str, chunk: RetrievedChunk) -> Self:
        """Copy the display fields of ``chunk``; retrieval internals (score, rank) are dropped."""
        fields = set(cls.model_fields) - {"alias"}
        return cls(alias=alias, **chunk.model_dump(include=fields))


class GenerationMeta(BaseModel):
    """How the result was produced. Token and latency totals cover every LLM call (retries too)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    prompt_version: str
    context_chunks: int = Field(ge=0, description="Chunks actually given to the LLM")
    llm_calls: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    llm_latency_ms: float = Field(default=0.0, ge=0)


class _ResultBase(BaseModel):
    """Fields shared by both outcomes. ``llm_answer`` and ``failures`` are for logs and eval only.

    ``context`` is every chunk the LLM was given, in prompt order (S1..Sk): what the model saw.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str
    filing: FilingRef
    meta: GenerationMeta
    context: list[Source] = Field(default_factory=list)
    llm_answer: LLMAnswer | None = None
    failures: list[str] = Field(default_factory=list)


class Answered(_ResultBase):
    """A validated answer. ``sources`` are the cited chunks: a subset of ``context``."""

    status: Literal["answered"] = "answered"
    answer: str
    calculation: str | None = None
    sources: list[Source] = Field(min_length=1)


class Refused(_ResultBase):
    """No answer. ``message`` is a code template, never LLM text."""

    status: Literal["refused"] = "refused"
    reason: RefusalReason
    message: str


GenerationResult = Annotated[Answered | Refused, Field(discriminator="status")]

generation_result_adapter: TypeAdapter[GenerationResult] = TypeAdapter(GenerationResult)
