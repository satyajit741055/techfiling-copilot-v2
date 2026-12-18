"""Retrieval metrics against golden labels: hit, MRR, recall, nDCG and precision at k.

Matching rules (see eval/golden/README.md):
- A chunk matches a relevant item when it comes from the item's ``doc_id`` and shares at least
  one element order with it. Labels are element-level, so re-chunking never invalidates them.
- Each item is credited at most once: finding any one copy of a fact is enough. A second copy
  adds no recall and no nDCG gain (otherwise recall could pass 1 and nDCG could pass 1).
- ``hit`` and ``MRR`` look for an answer-bearing item (grade 3): "did the top k contain the
  answer, and how high". ``recall`` and ``nDCG`` count every item (grades 1-3).
- Grouped records are scored per group and macro-averaged; a grouped record is a hit only if
  every group is a hit.

Usage: ``from retrieval_metrics import score_record``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel

from golden import GoldenRecord, RelevantItem, group_key

ANSWER_GRADE = 3


class Ranked(Protocol):
    """The two fields scoring needs from a retrieved chunk."""

    doc_id: str
    element_orders: list[int]


class ListScore(BaseModel):
    """Scores of one ranked list (a whole record, or one group of a grouped record)."""

    hit: bool
    reciprocal_rank: float
    recall: float
    ndcg: float
    precision: float
    found: int
    total: int
    retrieved: int
    first_answer_rank: int | None


class RecordScore(ListScore):
    """``ListScore`` for a record, plus per-group detail for grouped records."""

    groups_expected: list[str] | None = None
    groups_returned: list[str] | None = None
    group_recall: float | None = None
    per_group: dict[str, ListScore] | None = None


def matching_items(chunk: Ranked, items: Sequence[RelevantItem]) -> list[int]:
    """Indices of the items this chunk contains (same filing, at least one shared order)."""
    orders = set(chunk.element_orders)
    return [
        i
        for i, item in enumerate(items)
        if item.doc_id == chunk.doc_id and orders.intersection(item.value)
    ]


def dcg(gains: Sequence[int]) -> float:
    """Discounted cumulative gain: sum of (2^grade - 1) / log2(rank + 1), rank from 1."""
    return sum(
        (2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(gains, start=1)
    )


def score_list(
    items: Sequence[RelevantItem], chunks: Sequence[Ranked], k: int
) -> ListScore:
    """Score the top ``k`` of one ranked list against ``items``."""
    top = list(chunks)[:k]
    found: set[int] = set()
    gains: list[int] = []
    matched_chunks = 0
    first_answer_rank: int | None = None
    for rank, chunk in enumerate(top, start=1):
        hits = matching_items(chunk, items)
        new = [i for i in hits if i not in found]
        gains.append(max((items[i].relevance for i in new), default=0))
        matched_chunks += bool(hits)
        found.update(new)
        if first_answer_rank is None and any(
            items[i].relevance == ANSWER_GRADE for i in hits
        ):
            first_answer_rank = rank

    ideal = dcg(sorted((item.relevance for item in items), reverse=True)[:k])
    return ListScore(
        hit=first_answer_rank is not None,
        reciprocal_rank=1 / first_answer_rank if first_answer_rank else 0.0,
        recall=len(found) / len(items) if items else 0.0,
        ndcg=dcg(gains) / ideal if ideal else 0.0,
        precision=matched_chunks / len(top) if top else 0.0,
        found=len(found),
        total=len(items),
        retrieved=len(top),
        first_answer_rank=first_answer_rank,
    )


def expected_groups(record: GoldenRecord) -> list[str | int]:
    """The record's ``groups``, or in discovery mode the groups its labels come from."""
    if record.groups is not None:
        return list(record.groups)
    assert record.group_by is not None
    return sorted({group_key(i.doc_id, record.group_by) for i in record.relevant})


def score_record(
    record: GoldenRecord,
    results: Mapping[str | int | None, Sequence[Ranked]],
    k: int,
) -> RecordScore:
    """Score a positive record. ``results`` maps group -> ranked chunks (``None`` if ungrouped).

    Raises:
        ValueError: If the record is a negative (nothing to score).
    """
    if record.is_negative:
        raise ValueError(
            f"{record.id} is a negative record: retrieval metrics do not apply"
        )
    if record.group_by is None:
        return RecordScore(**score_list(record.relevant, results[None], k).model_dump())

    expected = expected_groups(record)
    per_group = {
        group: score_list(
            [
                i
                for i in record.relevant
                if group_key(i.doc_id, record.group_by) == group
            ],
            results.get(group, []),
            k,
        )
        for group in expected
    }
    scores = list(per_group.values())
    retrieved = sum(s.retrieved for s in scores)
    returned = [g for g, chunks in results.items() if g is not None and chunks]
    return RecordScore(
        hit=all(s.hit for s in scores),
        reciprocal_rank=_mean(s.reciprocal_rank for s in scores),
        recall=_mean(s.recall for s in scores),
        ndcg=_mean(s.ndcg for s in scores),
        precision=sum(s.precision * s.retrieved for s in scores) / retrieved
        if retrieved
        else 0.0,
        found=sum(s.found for s in scores),
        total=sum(s.total for s in scores),
        retrieved=retrieved,
        first_answer_rank=None,
        groups_expected=[str(g) for g in expected],
        groups_returned=[str(g) for g in returned],
        group_recall=sum(g in returned for g in expected) / len(expected),
        per_group={str(g): s for g, s in per_group.items()},
    )


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
