"""Record the step 1.2 eval: retrieval quality of each mode against the golden set.

Every golden record runs once per mode (dense, sparse, hybrid, hybrid_rerank) at the largest k;
smaller k are slices of that ranking (candidate limits don't depend on k, so the order is the same).
Grouped records run one search per group, with the group field added to the filters. Discovery
records (group_by without groups) first search the whole scope and keep the first ``group_limit``
groups in rank order. Negatives are run (latency, filter check) but not scored.

Writes two files to eval/results/retrieval_results/ (experiment log: retrieval_experiments.md there):
- ``summary/<date>_1.2[_<tag>].summary.json``: readable report. Per mode: ``overall`` (headline
  at k=5), ``metrics_by_k`` and breakdowns by category / difficulty / scope_type / doc, at every k.
- ``jsonl/<date>_1.2[_<tag>].jsonl``: the step record. One ``summary`` line per mode (same
  content) and one ``query`` line per mode and record (for failure analysis and later judging).

The reranker model is RERANKER_MODEL; the candidate limit is RETRIEVAL_CANDIDATE_LIMIT unless
``--candidate-limit`` is given.

Usage (from backend/, with the alias on a dense + BM25 collection):
    uv run python eval/scripts/record_retrieval_eval.py
    uv run python eval/scripts/record_retrieval_eval.py --modes dense hybrid --tag try_x
    $env:RERANKER_MODEL="BAAI/bge-reranker-base"; uv run python eval/scripts/record_retrieval_eval.py --modes hybrid_rerank --tag rerank_bge_base
    uv run python eval/scripts/record_retrieval_eval.py --dry-run     # print, don't write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, get_args

import numpy as np

from golden import DEFAULT_GOLDEN, GoldenRecord, group_key, load_goldens
from golden import YearRange as GoldenYearRange
from record_parse_eval import RESULTS_DIR, git_state
from retrieval_metrics import RecordScore, matching_items, score_record
from techfiling.core.config import get_settings
from techfiling.retrieval.models import (
    RetrievalFilter,
    RetrievalMode,
    RetrievedChunk,
    YearRange,
)
from techfiling.retrieval.retriever import Retriever
from techfiling.retrieval.search import TIE_FETCH_EXTRA
from techfiling.vector_store import qdrant as store

STEP = "1.2"
RETRIEVAL_RESULTS_DIR = RESULTS_DIR / "retrieval_results"
MODES: tuple[str, ...] = get_args(RetrievalMode)
K_VALUES = (1, 3, 5, 10)
PRIMARY_K = 5
DISCOVERY_POOL = 50
TOP_SAVED = 10
# Aggregate name -> RecordScore attribute.
METRICS = {
    "hit_rate": "hit",
    "mrr": "reciprocal_rank",
    "recall": "recall",
    "precision": "precision",
    "ndcg": "ndcg",
}
METRIC_LABELS = {
    "hit_rate": "Hit rate (answer in top k)",
    "mrr": "MRR",
    "recall": "Recall",
    "ndcg": "nDCG",
    "precision": "Precision",
}

type Results = dict[str | int | None, list[RetrievedChunk]]


def to_filter(
    record: GoldenRecord, group: str | int | None = None
) -> RetrievalFilter | None:
    """The record's retrieval scope (``doc_id`` and/or ``filters``), narrowed to one group."""
    fields: dict[str, Any] = {}
    if record.doc_id is not None:
        fields["doc_id"] = record.doc_id
    if record.filters is not None:
        f = record.filters
        fields |= {
            name: getattr(f, name)
            for name in ("ticker", "doc_id")
            if getattr(f, name) is not None
        }
        if isinstance(f.fiscal_year, GoldenYearRange):
            fields["fiscal_year"] = YearRange(
                gte=f.fiscal_year.gte, lte=f.fiscal_year.lte
            )
        elif f.fiscal_year is not None:
            fields["fiscal_year"] = f.fiscal_year
    if group is not None:
        assert record.group_by is not None
        fields[record.group_by] = group
    return RetrievalFilter(**fields) if fields else None


def discover_groups(
    retriever: Retriever, record: GoldenRecord, mode: str
) -> list[str | int]:
    """First ``group_limit`` distinct groups, in rank order, of one search over the whole scope."""
    assert record.group_by is not None and record.group_limit is not None
    groups: list[str | int] = []
    for chunk in retriever.retrieve(
        record.query, mode=mode, k=DISCOVERY_POOL, filters=to_filter(record)
    ):
        group = group_key(chunk.doc_id, record.group_by)
        if group not in groups:
            groups.append(group)
        if len(groups) == record.group_limit:
            break
    return groups


def run_record(
    retriever: Retriever, record: GoldenRecord, mode: str, k: int
) -> tuple[Results, float]:
    """Retrieve for one record (flat, or one search per group); return results and latency."""
    start = time.perf_counter()
    if record.group_by is None:
        results: Results = {
            None: retriever.retrieve(
                record.query, mode=mode, k=k, filters=to_filter(record)
            )
        }
    else:
        groups = (
            record.groups
            if record.groups is not None
            else discover_groups(retriever, record, mode)
        )
        results = {
            g: retriever.retrieve(
                record.query, mode=mode, k=k, filters=to_filter(record, g)
            )
            for g in groups
        }
    return results, (time.perf_counter() - start) * 1000


def filter_violations(record: GoldenRecord, results: Results) -> int:
    """Returned chunks outside the record's scope or its group. Must be 0."""
    return sum(
        not record.in_scope(c.doc_id)
        or (group is not None and group_key(c.doc_id, record.group_by) != group)
        for group, chunks in results.items()
        for c in chunks
    )


def top_chunks(record: GoldenRecord, results: Results) -> list[dict[str, Any]]:
    """The saved top chunks with their golden grade (0 = not relevant), for failure analysis."""
    per_list = TOP_SAVED if record.group_by is None else 3
    return [
        {
            **({"group": str(group)} if group is not None else {}),
            "rank": c.rank,
            "chunk_id": c.chunk_id,
            "score": round(c.score, 4),
            "grade": max(
                (
                    record.relevant[i].relevance
                    for i in matching_items(c, record.relevant)
                ),
                default=0,
            ),
        }
        for group, chunks in results.items()
        for c in chunks[:per_list]
    ]


def evaluate_mode(
    retriever: Retriever,
    records: Sequence[GoldenRecord],
    mode: str,
    k_values: Sequence[int] = K_VALUES,
) -> list[dict[str, Any]]:
    """One row per record: latency, filter violations, scores per k (None for negatives)."""
    max_k = max(k_values)
    rows = []
    for record in records:
        results, latency_ms = run_record(retriever, record, mode, max_k)
        scores: dict[int, RecordScore] | None = (
            None
            if record.is_negative
            else {k: score_record(record, results, k) for k in k_values}
        )
        rows.append(
            {
                "record": record,
                "latency_ms": latency_ms,
                "retrieved": sum(len(chunks) for chunks in results.values()),
                "filter_violations": filter_violations(record, results),
                "scores": scores,
                "top": top_chunks(record, results),
            }
        )
    return rows


def latency_stats(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    values = [r["latency_ms"] for r in rows]
    return {
        "latency_ms_mean": round(mean(values), 1),
        "latency_ms_p50": round(float(np.percentile(values, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(values, 95)), 1),
    }


def aggregate(rows: Sequence[dict[str, Any]], k: int) -> dict[str, Any]:
    """Counts, latency and filter checks over all rows; metric mean + std over positive rows."""
    scores = [r["scores"][k] for r in rows if r["scores"] is not None]
    retrieved = sum(r["retrieved"] for r in rows)
    violations = sum(r["filter_violations"] for r in rows)
    group_recalls = [s.group_recall for s in scores if s.group_recall is not None]
    out: dict[str, Any] = {
        "total_queries": len(rows),
        "positive_queries": len(scores),
        "negative_queries": len(rows) - len(scores),
        "grouped_queries": sum(r["record"].group_by is not None for r in rows),
        "filter_violations": violations,
        "filter_violation_rate": round(violations / retrieved, 4) if retrieved else 0.0,
        **latency_stats(rows),
    }
    if group_recalls:
        out["group_recall"] = round(mean(group_recalls), 4)
    for name, attr in METRICS.items():
        if scores:
            values = [float(getattr(s, attr)) for s in scores]
            out[name] = round(mean(values), 4)
            out[f"{name}_std"] = round(pstdev(values), 4)
    return out


def by_k(
    rows: Sequence[dict[str, Any]], k_values: Sequence[int] = K_VALUES
) -> dict[str, dict[str, Any]]:
    return {str(k): aggregate(rows, k) for k in k_values}


def breakdown(
    rows: Sequence[dict[str, Any]],
    key: Callable[[GoldenRecord], str],
    k_values: Sequence[int] = K_VALUES,
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{value: {k: aggregate}}`` per value of ``key(record)``."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[key(row["record"])].append(row)
    return {value: by_k(group, k_values) for value, group in sorted(groups.items())}


def summarize(
    mode: str, rows: Sequence[dict[str, Any]], k_values: Sequence[int] = K_VALUES
) -> dict[str, Any]:
    """The summary of one mode, in the same layout as the readable report."""
    metrics_by_k = by_k(rows, k_values)
    primary = metrics_by_k[str(PRIMARY_K if PRIMARY_K in k_values else max(k_values))]
    overall_keys = (
        *METRICS,
        "positive_queries",
        "negative_queries",
        "group_recall",
        "filter_violations",
        "latency_ms_p50",
        "latency_ms_p95",
    )
    return {
        "kind": "summary",
        "metric": "retrieval",
        "mode": mode,
        "k_values": list(k_values),
        "primary_k": PRIMARY_K,
        "overall": {
            "k": PRIMARY_K,
            **{key: primary.get(key) for key in overall_keys},
        },
        "metrics_by_k": metrics_by_k,
        "metrics_by_category": breakdown(rows, lambda r: r.category, k_values),
        "metrics_by_difficulty": breakdown(rows, lambda r: r.difficulty, k_values),
        "metrics_by_scope_type": breakdown(rows, lambda r: r.scope_type, k_values),
        "metrics_by_doc": breakdown(rows, lambda r: r.doc_id or r.scope_type, k_values),
    }


def query_lines(
    mode: str, rows: Sequence[dict[str, Any]], k_values: Sequence[int] = K_VALUES
) -> list[dict[str, Any]]:
    """The ``query`` records of one mode."""
    max_k = max(k_values)
    lines = []
    for row in rows:
        record: GoldenRecord = row["record"]
        scores = row["scores"]
        final = scores[max_k] if scores else None
        lines.append(
            {
                "kind": "query",
                "mode": mode,
                "id": record.id,
                "scope_type": record.scope_type,
                "category": record.category,
                "difficulty": record.difficulty,
                "latency_ms": round(row["latency_ms"], 1),
                "filter_violations": row["filter_violations"],
                "metrics": {
                    str(k): {
                        name: round(float(getattr(s, attr)), 4)
                        for name, attr in METRICS.items()
                    }
                    for k, s in scores.items()
                }
                if scores
                else None,
                "first_answer_rank": final.first_answer_rank if final else None,
                "found": final.found if final else None,
                "total": final.total if final else None,
                "group_recall": final.group_recall if final else None,
                "top": row["top"],
            }
        )
    return lines


def print_overall_by_k(summaries: Sequence[dict[str, Any]]) -> None:
    """One table per metric: rows are modes, columns are k (overall, all scored queries)."""
    k_values = summaries[0]["k_values"]
    for metric, label in METRIC_LABELS.items():
        print()
        print(f"{label:<28}" + "".join(f"{'k=' + str(k):>8}" for k in k_values))
        for s in summaries:
            print(
                f"  {s['mode']:<26}"
                + "".join(
                    f"{s['metrics_by_k'][str(k)][metric]:>8.3f}" for k in k_values
                )
            )


def print_breakdown(
    summaries: Sequence[dict[str, Any]], field: str, metric: str = "recall", k: int = 10
) -> None:
    names = sorted({name for s in summaries for name in s[field]})
    print()
    print(f"{METRIC_LABELS[metric]}@{k} by {field.removeprefix('metrics_by_')} (n)")
    print(f"{'':<28}" + "".join(f"{s['mode']:>15}" for s in summaries))
    for name in names:
        cell = summaries[0][field][name][str(k)]
        if metric not in cell:
            continue
        print(
            f"{name + ' (' + str(cell['positive_queries']) + ')':<28}"
            + "".join(f"{s[field][name][str(k)][metric]:>15.3f}" for s in summaries)
        )


def print_report(summaries: Sequence[dict[str, Any]]) -> None:
    overall = summaries[0]["overall"]
    print()
    print(
        f"{overall['positive_queries']} scored queries "
        f"({overall['negative_queries']} negatives run, not scored)"
    )
    print()
    header = (
        f"{'mode':<14} {'Hit@5':>6} {'R@5':>6} {'R@10':>6} {'MRR@10':>7} "
        f"{'nDCG@10':>8} {'P@5':>6} {'p50 ms':>7} {'p95 ms':>7} {'viol':>5}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        k5, k10 = s["metrics_by_k"]["5"], s["metrics_by_k"]["10"]
        print(
            f"{s['mode']:<14} {k5['hit_rate']:>6.3f} {k5['recall']:>6.3f} "
            f"{k10['recall']:>6.3f} {k10['mrr']:>7.3f} {k10['ndcg']:>8.3f} "
            f"{k5['precision']:>6.3f} {k5['latency_ms_p50']:>7.0f} "
            f"{k5['latency_ms_p95']:>7.0f} {k5['filter_violations']:>5}"
        )
    print()
    print(f"Overall by k ({overall['positive_queries']} scored queries)")
    print_overall_by_k(summaries)
    for field in ("metrics_by_category", "metrics_by_scope_type"):
        print_breakdown(summaries, field)


def main() -> int:
    settings = get_settings()
    ap = argparse.ArgumentParser(description="Record the step 1.2 retrieval eval")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument(
        "--candidate-limit",
        type=int,
        help="hybrid prefetch / rerank candidates (default: RETRIEVAL_CANDIDATE_LIMIT)",
    )
    ap.add_argument("--tag", help="suffix for the results files, e.g. rrf_k60")
    ap.add_argument("--out-dir", type=Path, default=RETRIEVAL_RESULTS_DIR)
    ap.add_argument("--dry-run", action="store_true", help="print only, don't write")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    records = load_goldens(args.golden)
    retriever = Retriever.from_settings(
        load_sparse=any(m != "dense" for m in args.modes),
        load_reranker="hybrid_rerank" in args.modes,
        candidate_limit=args.candidate_limit,
    )
    if retriever.sparse_encoder is None and any(m != "dense" for m in args.modes):
        raise SystemExit(
            "The served collection has no BM25 vectors; only --modes dense works"
        )

    summaries, lines = [], []
    for mode in args.modes:
        retriever.retrieve(records[0].query, mode=mode, k=1)  # warm-up, not timed
        rows = evaluate_mode(retriever, records, mode)
        summaries.append(summarize(mode, rows))
        lines.extend(query_lines(mode, rows))
        print(f"{mode}: done ({len(rows)} queries)")

    client = retriever.client
    collection = (
        store.alias_target(client, retriever.collection) or retriever.collection
    )
    meta = store.collection_metadata(client, collection)
    config = {
        "collection": collection,
        "chunk_run": meta.get("chunk_run"),
        "embedding_model": meta.get("embedding_model", {}).get("name"),
        "sparse_model": meta.get("sparse_model"),
        "reranker_model": settings.reranker_model
        if "hybrid_rerank" in args.modes
        else None,
        "candidate_limit": retriever.candidate_limit,
        "fusion": "qdrant RRF (default k=2)",
        "tie_break": f"rrf desc, dense cosine desc, chunk_id (fetch +{TIE_FETCH_EXTRA})",
        "golden": args.golden.name,
        "golden_sha256": hashlib.sha256(args.golden.read_bytes()).hexdigest()[:16],
    }
    print(f"\ncollection={collection}  candidate_limit={retriever.candidate_limit}")
    print_report(summaries)

    violations = sum(s["overall"]["filter_violations"] for s in summaries)
    if violations:
        print(f"\nPROBLEM: {violations} retrieved chunks outside their record's scope")
    if not args.dry_run:
        run = {"date": date.today().isoformat(), "step": STEP, **git_state()}
        stem = f"{run['date']}_{STEP}" + (f"_{args.tag}" if args.tag else "")
        report = {
            **run,
            "config": config,
            "k_values": list(K_VALUES),
            "primary_k": PRIMARY_K,
            "modes": {
                s["mode"]: {k: v for k, v in s.items() if k not in ("kind", "metric")}
                for s in summaries
            },
        }
        summary_path = args.out_dir / "summary" / f"{stem}.summary.json"
        record_path = args.out_dir / "jsonl" / f"{stem}.jsonl"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        record_path.write_text(
            "".join(
                json.dumps(line) + "\n"
                for line in [
                    *({**run, **config, **s} for s in summaries),
                    *({**run, **q} for q in lines),
                ]
            ),
            encoding="utf-8",
        )
        print(f"\nWrote {summary_path}")
        print(f"Wrote {record_path}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
