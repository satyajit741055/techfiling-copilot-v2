"""Grounded answer generation: the entry points used by the API, the eval and the Phase 2 agent.

    generate(question, chunks, *, llm)                       fixed chunks (isolated eval)
    finalize(question, filing, context, answer, *, meta)     validation + policy only (eval replay)
    answer_single_filing(question, ticker, year, *, ...)     retrieval + generate, nothing else

``decide`` is the policy: it turns the parse outcome and the validator's facts into ``Answered`` or
``Refused``. Backend failures (``LLMError``) propagate: an outage is not a refusal.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from techfiling.model_runtime.types import LLM, LLMError
from techfiling.retrieval.models import RetrievalFilter, RetrievalMode, RetrievedChunk

from .context import Context, build_context
from .models import (
    Answered,
    FilingRef,
    GenerationMeta,
    GenerationResult,
    LLMAnswer,
    RefusalReason,
    Refused,
    Source,
)
from .parsing import AnswerAttempt, request_answer
from .prompts import PROMPT_VERSION, build_messages
from .validation import Verification, verify

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_K = 5

REFUSAL_MESSAGES: dict[RefusalReason, str] = {
    "no_context": "I found no passages in the {filing} related to this question.",
    "insufficient_context": "The passages I found in the {filing} don't answer this question.",
    "invalid_output": "I couldn't produce a reliable answer from the {filing}. Try rephrasing the question.",
    "unverified": "I couldn't verify an answer against the {filing}, so I'm not showing one.",
}


class ChunkRetriever(Protocol):
    """What ``answer_single_filing`` needs from the retriever."""

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        k: int = 10,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]: ...


@dataclass(frozen=True)
class Decision:
    """The policy outcome: ``reason`` is None for an answer; ``citations`` are the aliases to show."""

    reason: RefusalReason | None
    citations: list[str]
    failures: list[str]


def decide(answer: LLMAnswer | None, verification: Verification | None) -> Decision:
    """Policy: drop invalid citations and keep the answer; refuse if none is valid or a number is ungrounded.

    A number found only in an uncited chunk is still refused (no auto-cite): with the answer absent,
    the model often takes a near-miss figure from a chunk it doesn't cite, and this catches it.
    """
    if answer is None or verification is None:
        return Decision("invalid_output", [], [])
    if answer.status == "insufficient_context":
        return Decision("insufficient_context", [], [])
    failures = verification.failures()
    if not verification.valid_citations or verification.ungrounded:
        return Decision("unverified", [], failures)
    return Decision(None, verification.valid_citations, failures)


def refusal_message(reason: RefusalReason, filing: FilingRef) -> str:
    """Code template, never LLM text, so a refusal can't hallucinate."""
    period = (
        f" (period ended {filing.period_end.isoformat()})" if filing.period_end else ""
    )
    label = f"{filing.ticker} 10-K for fiscal year {filing.fiscal_year}{period}"
    return REFUSAL_MESSAGES[reason].format(filing=label)


def _meta(
    llm: LLM, attempt: AnswerAttempt | None, prompt_version: str, context_chunks: int
) -> GenerationMeta:
    responses = attempt.responses if attempt else []
    return GenerationMeta(
        provider=llm.provider,
        model=responses[-1].model if responses else llm.model_name,
        prompt_version=prompt_version,
        context_chunks=context_chunks,
        llm_calls=len(responses),
        prompt_tokens=sum(r.prompt_tokens for r in responses),
        completion_tokens=sum(r.completion_tokens for r in responses),
        llm_latency_ms=sum(r.latency_ms for r in responses),
    )


def _sources(context: Context, aliases: Sequence[str]) -> list[Source]:
    return [Source.from_chunk(alias, context.sources[alias]) for alias in aliases]


def generate(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    llm: LLM,
    filing: FilingRef | None = None,
    context_k: int = DEFAULT_CONTEXT_K,
    prompt_version: str = PROMPT_VERSION,
) -> GenerationResult:
    """Answer ``question`` from the first ``context_k`` of ``chunks`` (best first).

    ``filing`` defaults to the filing of the first chunk; pass it when ``chunks`` may be empty.

    Raises:
        LLMError: If the LLM backend fails.
        ValueError: If both ``chunks`` and ``filing`` are empty.
    """
    chunks = list(chunks)[:context_k]
    if filing is None:
        if not chunks:
            raise ValueError("generate needs chunks or a filing")
        first = chunks[0]
        filing = FilingRef(
            ticker=first.ticker,
            fiscal_year=first.fiscal_year,
            period_end=first.period_end,
        )

    if not chunks:
        logger.info(
            "Refused (no_context) for %s FY%s, no LLM call",
            filing.ticker,
            filing.fiscal_year,
        )
        return Refused(
            question=question,
            filing=filing,
            meta=_meta(llm, None, prompt_version, 0),
            reason="no_context",
            message=refusal_message("no_context", filing),
        )

    context = build_context(chunks)
    attempt = request_answer(
        llm, build_messages(question, context, version=prompt_version)
    )
    return finalize(
        question,
        filing,
        context,
        attempt.answer,
        meta=_meta(llm, attempt, prompt_version, len(chunks)),
        parse_failures=[f"parse: {e}" for e in attempt.errors],
    )


def finalize(
    question: str,
    filing: FilingRef,
    context: Context,
    answer: LLMAnswer | None,
    *,
    meta: GenerationMeta,
    parse_failures: Sequence[str] = (),
) -> GenerationResult:
    """Validate a parsed answer and apply the policy. Deterministic, so the eval can replay it on
    saved answers after a validator change, without calling the LLM."""
    verification = verify(answer, context, question) if answer else None
    decision = decide(answer, verification)
    common = {
        "question": question,
        "filing": filing,
        "meta": meta,
        "context": _sources(context, list(context.sources)),
        "llm_answer": answer,
        "failures": [*parse_failures, *decision.failures],
    }
    logger.info(
        "%s for %s FY%s: calls=%d failures=%d",
        decision.reason or "Answered",
        filing.ticker,
        filing.fiscal_year,
        meta.llm_calls,
        len(common["failures"]),
    )
    if decision.reason is not None:
        return Refused(
            **common,
            reason=decision.reason,
            message=refusal_message(decision.reason, filing),
        )
    if answer is None:  # unreachable: decide() refuses when parsing failed
        raise RuntimeError("decide() answered without a parsed answer")
    return Answered(
        **common,
        answer=answer.answer,
        calculation=answer.calculation,
        sources=_sources(context, decision.citations),
    )


def answer_single_filing(
    question: str,
    ticker: str,
    fiscal_year: int,
    *,
    retriever: ChunkRetriever,
    llm: LLM,
    mode: RetrievalMode = "hybrid_rerank",
    context_k: int = DEFAULT_CONTEXT_K,
    prompt_version: str = PROMPT_VERSION,
) -> GenerationResult:
    """Retrieve the top ``context_k`` chunks from one filing, then ``generate``. Adds inputs, no logic."""
    chunks = retriever.retrieve(
        question,
        mode=mode,
        k=context_k,
        filters=RetrievalFilter(ticker=ticker, fiscal_year=fiscal_year),
    )
    filing = FilingRef(
        ticker=ticker,
        fiscal_year=fiscal_year,
        period_end=chunks[0].period_end if chunks else None,
    )
    return generate(
        question,
        chunks,
        llm=llm,
        filing=filing,
        context_k=context_k,
        prompt_version=prompt_version,
    )


def main() -> None:
    """Answer one question about one filing from the command line."""
    from techfiling.core.config import get_settings
    from techfiling.model_runtime.factory import create_llm
    from techfiling.retrieval.retriever import Retriever

    parser = argparse.ArgumentParser(
        description="Answer a question about one 10-K filing"
    )
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--ticker", required=True, help="e.g. AAPL")
    parser.add_argument(
        "--year", type=int, required=True, help="fiscal year, e.g. 2024"
    )
    parser.add_argument(
        "--json", action="store_true", help="print the full result as JSON"
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="list every chunk the LLM was given (* = cited)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="info logs")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    try:
        result = answer_single_filing(
            args.question,
            args.ticker.upper(),
            args.year,
            retriever=Retriever.from_settings(settings),
            llm=create_llm(settings=settings),
            context_k=settings.context_k,
            prompt_version=settings.prompt_version,
        )
    except LLMError as e:
        sys.exit(f"error: {e}")

    if args.json:
        print(result.model_dump_json(indent=2))
        return
    meta = result.meta
    cited = {s.alias for s in result.sources} if isinstance(result, Answered) else set()
    if isinstance(result, Answered):
        print(result.answer)
    else:
        print(f"[refused: {result.reason}] {result.message}")
    shown = (
        result.context
        if args.show_context
        else [s for s in result.context if s.alias in cited]
    )
    for s in shown:
        mark = "*" if s.alias in cited else " "
        print(
            f"  {mark} [{s.alias}] {s.section} {s.section_title} (elements {s.element_orders})"
        )
    for failure in result.failures:
        print(f"  ! {failure}")
    print(
        f"\n{result.filing.ticker} FY{result.filing.fiscal_year} | {meta.provider}/{meta.model} | prompt {meta.prompt_version} | "
        f"{meta.llm_calls} call(s), {meta.prompt_tokens}+{meta.completion_tokens} tokens, "
        f"{meta.llm_latency_ms:.0f} ms"
    )


if __name__ == "__main__":
    main()
