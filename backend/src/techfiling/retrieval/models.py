"""Data contracts for retrieval. ``RetrievedChunk`` is the hand-off to generation, citation checks and the eval."""

from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RetrievalMode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]

type NonEmpty[T] = Annotated[list[T], Field(min_length=1)]


class RetrievedChunk(BaseModel):
    """One chunk returned by the retriever, best first.

    Built from a Qdrant point payload. Payload fields not listed here are ignored.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    chunk_id: str
    doc_id: str
    ticker: str
    fiscal_year: int
    period_end: date
    section: str
    section_title: str
    type: Literal["text", "table"]
    breadcrumb: str
    text: str
    element_orders: list[int] = Field(min_length=1)
    table_id: str | None = None
    table_title: str | None = None
    units: str | None = None
    score: float
    rank: int = Field(ge=1)

    @classmethod
    def from_payload(
        cls, payload: dict[str, Any], *, score: float, rank: int
    ) -> "RetrievedChunk":
        """Validate a Qdrant payload and attach this result's score and 1-based rank."""
        return cls.model_validate({**payload, "score": score, "rank": rank})


class YearRange(BaseModel):
    """Inclusive fiscal-year range."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gte: int
    lte: int

    @model_validator(mode="after")
    def _ordered(self) -> "YearRange":
        if self.gte > self.lte:
            raise ValueError(f"range gte {self.gte} > lte {self.lte}")
        return self


class RetrievalFilter(BaseModel):
    """Which filings to search. Each field is one value or a non-empty list (any of); fields are ANDed.

    ``fiscal_year`` also accepts a range. ``RetrievalFilter(doc_id="AAPL_10-K_2021")`` is one filing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str | NonEmpty[str] | None = None
    ticker: str | NonEmpty[str] | None = None
    fiscal_year: int | NonEmpty[int] | YearRange | None = None
