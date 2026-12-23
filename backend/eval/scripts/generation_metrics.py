"""Generation metrics against the golden set (step 1.3): pure functions, no model calls.

One case = one golden record + the chunks the LLM was given + its ``GenerationResult``.

- ``should_answer`` is decided by the caller: in the isolated eval it is the variant (``gold`` and
  ``gold_distractors`` contain the answer, ``no_gold`` doesn't); in the pipeline it is the record's
  ``answerable``.
- **Numeric correctness:** every ``expected_values`` entry appears in the answer (same matching as the
  label check). Only records with expected values; a refusal counts as not correct.
- **Refusals:** a refusal when the answer was there is a false refusal; an answer when it wasn't is a
  hallucination.
- **Citations:** gold facts are the record's grade-3/2 items; a chunk carries a fact when it shares an
  element order with it (as in retrieval). Recall = gold facts cited / gold facts in the context (any
  copy counts once). Precision = cited chunks carrying any labelled item (all grades) / cited chunks.
- **Context (pipeline only):** retrieval metrics at ``k = context_k`` on exactly the chunks the LLM saw
  (hit = a grade-3 chunk is there; recall = labelled facts there / labelled facts). ``None`` in the
  isolated eval, where we chose the context.
- Every aggregate is ``{"value", "n"}``: the n is the number of cases the metric applies to.

Usage: ``from generation_metrics import score_case, summarize``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel

from golden import GoldenRecord, RelevantItem, expected_mention, same_value
from retrieval_metrics import Ranked, matching_items, score_list
from techfiling.generation.models import Answered, GenerationResult, Refused
from techfiling.generation.validation import find_numbers

GOLD_GRADES = frozenset({2, 3})
ParseOutcome = Literal["first_call", "repaired", "failed"]


class CaseScore(BaseModel):
    """Code metrics of one case. ``None`` means the metric doesn't apply to this case."""

    should_answer: bool
    answered: bool
    refusal_reason: str | None
    false_refusal: bool | None
    hallucinated: bool | None
    numeric_correct: bool | None
    values_found: list[str]
    values_missing: list[str]
    gold_facts_in_context: int
    gold_facts_cited: int | None
    citation_recall: float | None
    citation_precision: float | None
    cited_aliases: int
    invalid_aliases: int
    parse: ParseOutcome
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    llm_latency_ms: float
    # Pipeline only (None in the isolated eval and for negatives).
    context_hit: bool | None = None
    context_recall: float | None = None
    context_precision: float | None = None
    context_rr: float | None = None
    retrieval_latency_ms: float | None = None


def gold_facts(record: GoldenRecord) -> list[RelevantItem]:
    """The facts that answer (grade 3) or support (grade 2) the question."""
    return [item for item in record.relevant if item.relevance in GOLD_GRADES]


def facts_carried(items: Sequence[RelevantItem], chunks: Iterable[Ranked]) -> set[int]:
    """Indices of the items at least one of ``chunks`` carries."""
    return {i for chunk in chunks for i in matching_items(chunk, items)}


def values_in_answer(record: GoldenRecord, answer: str) -> tuple[list[str], list[str]]:
    """Labels of the expected values found in / missing from ``answer``."""
    numbers = find_numbers(answer)
    found, missing = [], []
    for value in record.expected_values:
        target = expected_mention(value)
        hit = any(same_value(target, n) for n in numbers)
        (found if hit else missing).append(value.label)
    return found, missing


def parse_outcome(result: GenerationResult) -> ParseOutcome:
    if isinstance(result, Refused) and result.reason == "invalid_output":
        return "failed"
    return (
        "repaired"
        if any(f.startswith("parse:") for f in result.failures)
        else "first_call"
    )


def alias_counts(result: GenerationResult) -> tuple[int, int]:
    """Aliases the model cited on an 'answered' reply, and how many don't exist in the context."""
    llm = result.llm_answer
    if llm is None or llm.status != "answered":
        return 0, 0
    cited = list(dict.fromkeys(c.strip().upper() for c in llm.citations))
    known = {s.alias for s in result.context}
    return len(cited), sum(a not in known for a in cited)


def score_case(
    record: GoldenRecord, result: GenerationResult, *, should_answer: bool
) -> CaseScore:
    answered = isinstance(result, Answered)
    facts = gold_facts(record)
    in_context = facts_carried(facts, result.context)

    numeric_correct: bool | None = None
    found: list[str] = []
    missing: list[str] = []
    if should_answer and record.expected_values:
        if answered:
            found, missing = values_in_answer(record, result.answer)
        else:
            missing = [v.label for v in record.expected_values]
        numeric_correct = answered and not missing

    cited_facts = recall = precision = None
    if answered and should_answer:
        cited_facts = len(facts_carried(facts, result.sources) & in_context)
        recall = cited_facts / len(in_context) if in_context else None
        precision = sum(
            bool(matching_items(s, record.relevant)) for s in result.sources
        ) / len(result.sources)

    cited, invalid = alias_counts(result)
    meta = result.meta
    return CaseScore(
        should_answer=should_answer,
        answered=answered,
        refusal_reason=None if answered else result.reason,
        false_refusal=(not answered) if should_answer else None,
        hallucinated=None if should_answer else answered,
        numeric_correct=numeric_correct,
        values_found=found,
        values_missing=missing,
        gold_facts_in_context=len(in_context),
        gold_facts_cited=cited_facts,
        citation_recall=recall,
        citation_precision=precision,
        cited_aliases=cited,
        invalid_aliases=invalid,
        parse=parse_outcome(result),
        llm_calls=meta.llm_calls,
        prompt_tokens=meta.prompt_tokens,
        completion_tokens=meta.completion_tokens,
        llm_latency_ms=meta.llm_latency_ms,
    )


def context_scores(
    record: GoldenRecord, chunks: Sequence[Ranked], k: int, retrieval_latency_ms: float
) -> dict:
    """Pipeline fields of ``CaseScore`` for the chunks the LLM saw (no labels: latency only)."""
    if record.is_negative:
        return {"retrieval_latency_ms": retrieval_latency_ms}
    s = score_list(record.relevant, chunks, k)
    return {
        "context_hit": s.hit,
        "context_recall": s.recall,
        "context_precision": s.precision,
        "context_rr": s.reciprocal_rank,
        "retrieval_latency_ms": retrieval_latency_ms,
    }


def _metric(values: Iterable[float | bool | None]) -> dict[str, float | int | None]:
    """Mean over the cases the metric applies to (``None`` is skipped), with its n."""
    kept = [float(v) for v in values if v is not None]
    return {"value": round(sum(kept) / len(kept), 4) if kept else None, "n": len(kept)}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100)."""
    if not values:
        return None
    ordered = sorted(values)
    return round(
        ordered[min(len(ordered) - 1, max(0, round(q / 100 * len(ordered)) - 1))], 1
    )


def summarize(cases: Sequence[CaseScore]) -> dict:
    """Aggregate code metrics of a set of cases (one variant, one category, ...)."""
    cited = sum(c.cited_aliases for c in cases)
    invalid = sum(c.invalid_aliases for c in cases)
    latencies = [c.llm_latency_ms for c in cases if c.llm_calls]
    retrieval = [
        c.retrieval_latency_ms for c in cases if c.retrieval_latency_ms is not None
    ]
    total = [
        c.retrieval_latency_ms + c.llm_latency_ms
        for c in cases
        if c.retrieval_latency_ms is not None
    ]
    return {
        "cases": len(cases),
        "outcomes": dict(
            Counter("answered" if c.answered else c.refusal_reason for c in cases)
        ),
        "numeric_correctness": _metric(c.numeric_correct for c in cases),
        "false_refusal_rate": _metric(c.false_refusal for c in cases),
        "hallucination_rate": _metric(c.hallucinated for c in cases),
        "citation_recall": _metric(c.citation_recall for c in cases),
        "citation_precision": _metric(c.citation_precision for c in cases),
        "citation_validity": {
            "value": round(1 - invalid / cited, 4) if cited else None,
            "n": cited,
        },
        "unverified_rate": _metric(c.refusal_reason == "unverified" for c in cases),
        "parse_first_call_rate": _metric(c.parse == "first_call" for c in cases),
        "parse_repaired_rate": _metric(c.parse == "repaired" for c in cases),
        "parse_failed_rate": _metric(c.parse == "failed" for c in cases),
        "llm_calls": sum(c.llm_calls for c in cases),
        "prompt_tokens": sum(c.prompt_tokens for c in cases),
        "completion_tokens": sum(c.completion_tokens for c in cases),
        "llm_latency_ms_p50": percentile(latencies, 50),
        "llm_latency_ms_p95": percentile(latencies, 95),
        "context_hit_rate": _metric(c.context_hit for c in cases),
        "context_recall": _metric(c.context_recall for c in cases),
        "context_precision": _metric(c.context_precision for c in cases),
        "context_mrr": _metric(c.context_rr for c in cases),
        "retrieval_latency_ms_p50": percentile(retrieval, 50),
        "retrieval_latency_ms_p95": percentile(retrieval, 95),
        "total_latency_ms_p50": percentile(total, 50),
        "total_latency_ms_p95": percentile(total, 95),
    }
