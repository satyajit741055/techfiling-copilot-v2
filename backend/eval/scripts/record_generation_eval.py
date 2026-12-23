"""Record the step 1.3 generation eval: the generator on frozen contexts (isolated mode).

Records: ``single_doc`` records + negatives scoped to one filing. Variants per record (``context_k``):
- ``gold``: one chunk per grade-3/2 fact (its best-ranked copy), nothing else. Expected: answered.
- ``gold_distractors``: the retriever's top k in that filing, with every grade-3/2 fact guaranteed (a
  missing fact's best-ranked copy replaces the lowest-ranked chunk whose removal loses no fact:
  unlabelled first, then grade 1 only, then a redundant copy). Expected: answered.
- ``no_gold``: the top k after removing every labelled chunk (all grades). Expected: refused.
  Negatives (no labels) only get this variant: their real top k.
"Best-ranked copy" = best rank in the top ``candidate_limit`` (hybrid_rerank); a copy outside it comes
from the chunk files (lowest chunk index) and goes last.

The contexts are built once and cached in eval/golden/generation_contexts.jsonl (needs Qdrant and the
retriever models); later runs only need the LLM. ``--rebuild-contexts`` rebuilds them; a cache built
from a different golden file or context_k is refused.

Isolated runs write to eval/results/generation_results/, pipeline runs to eval/results/pipeline_results/
(same layout, ``_pipeline`` instead of ``_isolated`` in the names):
- ``jsonl/<date>_1.3_isolated[_<tag>].jsonl``: one ``summary`` line + one ``case`` line per (record,
  variant): question, every chunk the LLM saw (with its labelled grade), the full result, expected
  answer and values, code metrics. Self-contained, so the judge needs nothing else.
- ``summary/<date>_1.3_isolated[_<tag>].summary.json``: readable report, by variant and category.
- ``summary/<date>_1.3_isolated[_<tag>].review.md``: 15 cases for the manual read.

Usage (from backend/; Ollama running; Qdrant only for the first run):
    uv run python eval/scripts/record_generation_eval.py --dry-run          # contexts + counts only
    uv run python eval/scripts/record_generation_eval.py --limit 5 --tag smoke
    uv run python eval/scripts/record_generation_eval.py
    uv run python eval/scripts/record_generation_eval.py --show eval/results/generation_results/jsonl/<file>.jsonl
    uv run python eval/scripts/record_generation_eval.py --compare <a>.jsonl <b>.jsonl
    uv run python eval/scripts/record_generation_eval.py --rescore <file>.jsonl   # after a validator change
    uv run python eval/scripts/record_generation_eval.py --mode pipeline         # needs Qdrant
    uv run python eval/scripts/record_generation_eval.py --attribute <pipeline>.jsonl <isolated>.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from generation_metrics import (
    CaseScore,
    context_scores,
    gold_facts,
    score_case,
    summarize,
)
from golden import (
    DEFAULT_GOLDEN,
    GOLDEN_DIR,
    GoldenRecord,
    load_goldens,
    ticker_of,
    year_of,
)
from record_parse_eval import RESULTS_DIR, git_state
from retrieval_metrics import matching_items
from techfiling.core.config import get_settings
from techfiling.generation.context import build_context
from techfiling.generation.generator import answer_single_filing, finalize, generate
from techfiling.generation.models import (
    Answered,
    FilingRef,
    generation_result_adapter,
)
from techfiling.model_runtime.factory import create_llm
from techfiling.model_runtime.types import ChatMessage, LLMError
from techfiling.retrieval.models import RetrievalFilter, RetrievedChunk
from techfiling.vector_store import qdrant as store

STEP = "1.3"
GENERATION_RESULTS_DIR = RESULTS_DIR / "generation_results"
PIPELINE_RESULTS_DIR = RESULTS_DIR / "pipeline_results"
CONTEXTS_PATH = GOLDEN_DIR / "generation_contexts.jsonl"
VARIANTS = ("gold", "gold_distractors", "no_gold")
SHOULD_ANSWER = {"gold": True, "gold_distractors": True, "no_gold": False}
POOL_MODE = "hybrid_rerank"


class FrozenContext(BaseModel):
    """The chunks one case gives the LLM, best first."""

    id: str
    variant: str
    chunks: list[RetrievedChunk]
    gold_positions: list[int]  # 1-based positions of chunks carrying a grade-3/2 fact


def eval_records(records: Sequence[GoldenRecord]) -> list[GoldenRecord]:
    """Records the single-filing generator can answer: single_doc + negatives with a doc_id."""
    return [
        r
        for r in records
        if r.scope_type == "single_doc" or (r.is_negative and r.doc_id is not None)
    ]


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# --- contexts -------------------------------------------------------------------------------------


def build_contexts(
    record: GoldenRecord,
    pool: Sequence[RetrievedChunk],
    filing_chunks: Sequence[RetrievedChunk],
    k: int,
) -> list[FrozenContext]:
    """The variants of one record from its candidate pool (ranked) and all chunks of its filing."""
    facts = gold_facts(record)

    def frozen(variant: str, chunks: list[RetrievedChunk]) -> FrozenContext:
        positions = [
            i for i, c in enumerate(chunks, start=1) if matching_items(c, facts)
        ]
        return FrozenContext(
            id=record.id, variant=variant, chunks=chunks, gold_positions=positions
        )

    unlabelled = [c for c in pool if not matching_items(c, record.relevant)]
    no_gold = frozen("no_gold", unlabelled[:k])
    if record.is_negative:
        return [no_gold]

    rank = {c.chunk_id: i for i, c in enumerate(pool)}
    outside = len(pool)

    def best_copy(item_index: int) -> RetrievedChunk:
        in_pool = [c for c in pool if item_index in matching_items(c, facts)]
        if in_pool:
            return in_pool[0]
        copies = [c for c in filing_chunks if item_index in matching_items(c, facts)]
        if not copies:
            raise ValueError(f"{record.id}: no chunk carries gold fact {item_index}")
        return copies[0]

    def by_rank(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return sorted(chunks, key=lambda c: rank.get(c.chunk_id, outside))

    order = sorted(range(len(facts)), key=lambda i: (-facts[i].relevance, i))
    gold: list[RetrievedChunk] = []
    for i in order:
        if not any(i in matching_items(c, facts) for c in gold):
            gold.append(best_copy(i))
    if len(gold) > k:
        raise ValueError(f"{record.id}: {len(gold)} gold chunks > context_k {k}")

    def replaceable(mixed: list[RetrievedChunk]) -> int:
        """Lowest-ranked chunk whose removal loses no gold fact: unlabelled first, then grade 1
        only, then a redundant copy of a fact another chunk still carries."""
        for keep in (
            lambda c, _: not matching_items(c, record.relevant),
            lambda c, _: not matching_items(c, facts),
            lambda c, rest: all(
                any(i in matching_items(o, facts) for o in rest)
                for i in matching_items(c, facts)
            ),
        ):
            for j in reversed(range(len(mixed))):
                if keep(mixed[j], mixed[:j] + mixed[j + 1 :]):
                    return j
        raise ValueError(
            f"{record.id}: every chunk in the top {k} carries a unique fact"
        )

    mixed = list(pool[:k])
    for i in order:
        if not any(i in matching_items(c, facts) for c in mixed):
            mixed[replaceable(mixed)] = best_copy(i)

    return [
        frozen("gold", by_rank(gold)),
        frozen("gold_distractors", by_rank(mixed)),
        no_gold,
    ]


def load_filing_chunks(chunk_dir: Path, doc_id: str) -> list[RetrievedChunk]:
    """Every chunk of a filing, in chunk order, as ``RetrievedChunk`` (rank = position)."""
    lines = (
        (chunk_dir / f"{doc_id}.chunks.jsonl").read_text(encoding="utf-8").splitlines()
    )
    return [
        RetrievedChunk.from_payload(
            store.build_payload(json.loads(line)), score=0.0, rank=i
        )
        for i, line in enumerate(lines, start=1)
        if line.strip()
    ]


def build_all_contexts(
    records: Sequence[GoldenRecord], k: int, golden: Path, out: Path
) -> None:
    from techfiling.retrieval.retriever import Retriever

    settings = get_settings()
    retriever = Retriever.from_settings(settings)
    client = retriever.client
    collection = (
        store.alias_target(client, retriever.collection) or retriever.collection
    )
    meta = store.collection_metadata(client, collection)
    chunk_dir = settings.data_dir / "chunks" / meta["chunk_run"]
    header = {
        "kind": "meta",
        "built": date.today().isoformat(),
        "golden": golden.name,
        "golden_sha256": sha16(golden),
        "context_k": k,
        "collection": collection,
        "chunk_run": meta["chunk_run"],
        "pool_mode": POOL_MODE,
        "candidate_limit": retriever.candidate_limit,
        "reranker_model": settings.reranker_model,
    }
    lines = [json.dumps(header)]
    filing_cache: dict[str, list[RetrievedChunk]] = {}
    for n, record in enumerate(records, start=1):
        assert record.doc_id is not None
        pool = retriever.retrieve(
            record.query,
            mode=POOL_MODE,
            k=retriever.candidate_limit,
            filters=RetrievalFilter(doc_id=record.doc_id),
        )
        if record.doc_id not in filing_cache:
            filing_cache[record.doc_id] = load_filing_chunks(chunk_dir, record.doc_id)
        for ctx in build_contexts(record, pool, filing_cache[record.doc_id], k):
            lines.append(json.dumps({"kind": "context", **ctx.model_dump(mode="json")}))
        print(f"  contexts {n}/{len(records)} {record.id}", end="\r")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out} ({len(lines) - 1} contexts)")


def load_contexts(
    path: Path, golden: Path, k: int
) -> tuple[dict, dict[tuple[str, str], FrozenContext]]:
    lines = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    header = lines[0]
    if header["golden_sha256"] != sha16(golden) or header["context_k"] != k:
        raise SystemExit(
            f"{path.name} was built from golden {header['golden_sha256']} with context_k "
            f"{header['context_k']}; now golden {sha16(golden)}, context_k {k}. "
            "Run with --rebuild-contexts."
        )
    contexts = {
        (c["id"], c["variant"]): FrozenContext.model_validate(c) for c in lines[1:]
    }
    return header, contexts


# --- run ------------------------------------------------------------------------------------------


def grade_of(source_orders: list[int], doc_id: str, record: GoldenRecord) -> int | None:
    grades = [
        item.relevance
        for item in record.relevant
        if item.doc_id == doc_id and set(source_orders).intersection(item.value)
    ]
    return max(grades) if grades else None


def case_line(
    record: GoldenRecord,
    variant: str,
    gold_positions: list[int],
    result,
    score: CaseScore,
) -> dict:
    return {
        "kind": "case",
        "id": record.id,
        "variant": variant,
        "category": record.category,
        "difficulty": record.difficulty,
        "doc_id": record.doc_id,
        "question": record.query,
        "expected_answer": record.expected_answer,
        "expected_values": [v.model_dump() for v in record.expected_values],
        "answerable": record.answerable,
        "should_answer": score.should_answer,
        "gold_positions": gold_positions,
        "context": [
            {
                "alias": s.alias,
                "chunk_id": s.chunk_id,
                "element_orders": s.element_orders,
                "grade": grade_of(s.element_orders, s.doc_id, record),
                "text": s.text,
            }
            for s in result.context
        ],
        "result": result.model_dump(mode="json"),
        "scores": score.model_dump(),
    }


HEADLINES = {
    # name: (variant, metric).
    # Isolated: the realistic variant for quality, no_gold for hallucination, gold for the ceiling.
    "isolated": {
        "numeric_correctness": ("gold_distractors", "numeric_correctness"),
        "hallucination_rate": ("no_gold", "hallucination_rate"),
        "false_refusal_rate": ("gold_distractors", "false_refusal_rate"),
        "citation_recall": ("gold_distractors", "citation_recall"),
        "numeric_correctness_ceiling": ("gold", "numeric_correctness"),
    },
    # Pipeline: end-to-end correct for the numeric questions (narrative ones need the judge).
    "pipeline": {
        "context_hit_rate": ("pipeline", "context_hit_rate"),
        "context_recall": ("pipeline", "context_recall"),
        "end_to_end_numeric_correct": ("pipeline", "numeric_correctness"),
        "false_refusal_rate": ("pipeline", "false_refusal_rate"),
        "hallucination_rate_negatives": ("pipeline", "hallucination_rate"),
        "citation_recall": ("pipeline", "citation_recall"),
    },
}
METRICS = (
    ("numeric_correctness", "Numeric correctness"),
    ("false_refusal_rate", "False refusal rate"),
    ("hallucination_rate", "Hallucination rate"),
    ("citation_recall", "Citation recall"),
    ("citation_precision", "Citation precision"),
    ("citation_validity", "Citation validity"),
    ("unverified_rate", "Unverified (validator) rate"),
    ("parse_first_call_rate", "Parsed on 1st call"),
)
CONTEXT_METRICS = (
    ("context_hit_rate", "Context hit rate"),
    ("context_recall", "Context recall"),
    ("context_precision", "Context precision"),
    ("context_mrr", "Context MRR"),
)


def report(rows: Sequence[tuple[str, str, CaseScore]], mode: str = "isolated") -> dict:
    """``rows`` = (category, variant, score). Overall pools every case: each metric only counts the
    cases it applies to (numeric correctness: answerable variants; hallucination: no_gold; ...)."""
    by_variant: dict[str, list[CaseScore]] = defaultdict(list)
    by_category: dict[str, dict[str, list[CaseScore]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for category, variant, score in rows:
        by_variant[variant].append(score)
        by_category[variant][category].append(score)
    variants = {
        v: summarize(by_variant[v]) for v in (*VARIANTS, "pipeline") if by_variant[v]
    }
    return {
        "headline": {
            name: {"variant": v, **variants[v][metric]}
            for name, (v, metric) in HEADLINES[mode].items()
            if v in variants
        },
        "overall": summarize([score for _, _, score in rows]),
        "by_variant": variants,
        "by_category": {
            v: {c: summarize(s) for c, s in sorted(cats.items())}
            for v, cats in by_category.items()
        },
    }


def _cell(metric: dict) -> str:
    return (
        "-" if metric["value"] is None else f"{metric['value']:.3f} (n={metric['n']})"
    )


def print_report(summary: dict) -> None:
    print("\nHeadline")
    for name, m in summary["headline"].items():
        print(f"  {name:30} {_cell(m):>16}   [{m['variant']}]")

    overall = summary["overall"]
    print(f"\nOverall ({overall['cases']} cases, outcomes {overall['outcomes']})")
    pipeline = "pipeline" in summary["by_variant"]
    columns = ["overall", *summary["by_variant"]]
    print(f"{'metric':30}" + "".join(f"{c:>20}" for c in columns))
    for key, label in (*CONTEXT_METRICS, *METRICS) if pipeline else METRICS:
        cells = [_cell(overall[key])] + [
            _cell(summary["by_variant"][v][key]) for v in summary["by_variant"]
        ]
        print(f"{label:30}" + "".join(f"{c:>20}" for c in cells))
    latencies = [("LLM", "llm_latency_ms")]
    if pipeline:
        latencies += [
            ("Retrieval", "retrieval_latency_ms"),
            ("Total", "total_latency_ms"),
        ]
    for label, key in latencies:
        print(
            f"{label + ' latency p50 / p95 ms':30}"
            + "".join(
                f"{str(s[key + '_p50']) + ' / ' + str(s[key + '_p95']):>20}"
                for s in [overall, *summary["by_variant"].values()]
            )
        )

    if pipeline:
        print("\nBy category (pipeline)")
        print(
            f"{'category':22}{'context hit':>16}{'context recall':>17}{'numeric':>16}"
            f"{'false refusal':>17}{'cit recall':>16}"
        )
        for category, c in summary["by_category"]["pipeline"].items():
            print(
                f"{category:22}{_cell(c['context_hit_rate']):>16}"
                f"{_cell(c['context_recall']):>17}{_cell(c['numeric_correctness']):>16}"
                f"{_cell(c['false_refusal_rate']):>17}{_cell(c['citation_recall']):>16}"
            )
        return

    print("\nBy category")
    print(
        f"{'category':22}{'numeric (gd)':>16}{'false ref (gd)':>17}"
        f"{'cit recall (gd)':>18}{'halluc (no_gold)':>19}"
    )
    gd = summary["by_category"].get("gold_distractors", {})
    ng = summary["by_category"].get("no_gold", {})
    for category in sorted(set(gd) | set(ng)):
        g, n = gd.get(category), ng.get(category)
        print(
            f"{category:22}"
            f"{_cell(g['numeric_correctness']) if g else '-':>16}"
            f"{_cell(g['false_refusal_rate']) if g else '-':>17}"
            f"{_cell(g['citation_recall']) if g else '-':>18}"
            f"{_cell(n['hallucination_rate']) if n else '-':>19}"
        )


def show(jsonl: Path) -> int:
    """Re-print the report from a results file (saved scores, no LLM) and rewrite its summary."""
    lines = [
        json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()
    ]
    run = {
        k: v
        for k, v in lines[0].items()
        if k not in ("kind", "headline", "overall", "by_variant", "by_category")
    }
    rows = [
        (c["category"], c["variant"], CaseScore.model_validate(c["scores"]))
        for c in lines
        if c["kind"] == "case"
    ]
    summary = report(rows, run.get("mode", "isolated"))
    print(
        f"{jsonl.name} | {run['provider']}/{run['model']} | prompt {run['prompt_version']} | "
        f"context_k {run['context_k']} | commit {run['git_commit']}"
    )
    print_report(summary)
    out = jsonl.parent.parent / "summary" / f"{jsonl.stem}.summary.json"
    out.write_text(
        json.dumps({**run, **summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {out}")
    return 0


def rescore(
    jsonl: Path, contexts_path: Path, golden: Path, tag: str | None = None
) -> int:
    """Replay validation + policy (``finalize``) on the saved LLM answers with the current code, and
    write ``<stem>_rescored``: a validator or policy change is measured without calling the LLM.
    Unparsed replies (no saved answer) are kept as they were: parsing can't be replayed without the
    raw text."""
    lines = [
        json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()
    ]
    run = {
        k: v
        for k, v in lines[0].items()
        if k not in ("kind", "headline", "overall", "by_variant", "by_category")
    }
    if run.get("mode") == "pipeline":
        raise SystemExit(
            "pipeline runs can't be rescored: their contexts aren't frozen"
        )
    if run["contexts_sha256"] != sha16(contexts_path):
        raise SystemExit(f"{jsonl.name} was run on other contexts than {contexts_path}")
    _, contexts = load_contexts(contexts_path, golden, run["context_k"])
    records = {r.id: r for r in load_goldens(golden)}

    out_lines, rows, changed = [], [], []
    for case in (c for c in lines if c["kind"] == "case"):
        record, ctx = records[case["id"]], contexts[(case["id"], case["variant"])]
        saved = generation_result_adapter.validate_python(case["result"])
        result = saved
        if saved.llm_answer is not None:
            result = finalize(
                saved.question,
                saved.filing,
                build_context(ctx.chunks[: run["context_k"]]),
                saved.llm_answer,
                meta=saved.meta,
                parse_failures=[f for f in saved.failures if f.startswith("parse: ")],
            )
        if result.status != saved.status or getattr(result, "reason", None) != getattr(
            saved, "reason", None
        ):
            changed.append(
                (case["id"], case["variant"], _outcome(saved), _outcome(result))
            )
        score = score_case(record, result, should_answer=SHOULD_ANSWER[ctx.variant])
        rows.append((record.category, ctx.variant, score))
        out_lines.append(
            case_line(record, ctx.variant, ctx.gold_positions, result, score)
        )
    out_lines += [c for c in lines if c["kind"] == "error"]

    summary = report(rows)
    run["rescored"] = {
        "date": date.today().isoformat(),
        "from": jsonl.name,
        **git_state(),
    }
    run["golden_sha256"] = sha16(golden)
    print(
        f"{jsonl.name} rescored | prompt {run['prompt_version']} | {len(changed)} outcomes changed"
    )
    for key in changed:
        print(f"  {key[0]} {key[1]:16} {key[2]} -> {key[3]}")
    print_report(summary)
    stem = f"{jsonl.stem}_rescored" + (f"_{tag}" if tag else "")
    out = jsonl.parent / f"{stem}.jsonl"
    out.write_text(
        "".join(
            json.dumps(line, ensure_ascii=False) + "\n"
            for line in [{"kind": "summary", **run, **summary}, *out_lines]
        ),
        encoding="utf-8",
    )
    (jsonl.parent.parent / "summary" / f"{stem}.summary.json").write_text(
        json.dumps({**run, **summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {out}")
    return 0


def _outcome(result) -> str:
    return "answered" if isinstance(result, Answered) else f"refused:{result.reason}"


def _load_run(jsonl: Path) -> tuple[dict, dict[tuple[str, str], dict]]:
    lines = [
        json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()
    ]
    cases = {(c["id"], c["variant"]): c for c in lines if c["kind"] == "case"}
    rows = [
        (c["category"], c["variant"], CaseScore.model_validate(c["scores"]))
        for c in cases.values()
    ]
    # Recomputed from the saved scores, so files written before a report change still compare.
    return {**lines[0], **report(rows, lines[0].get("mode", "isolated"))}, cases


def case_ok(case: dict) -> bool:
    """Good outcome: answerable -> answered (and numerically correct where values exist);
    not answerable -> refused."""
    s = case["scores"]
    if not s["should_answer"]:
        return not s["answered"]
    return s["answered"] and s["numeric_correct"] is not False


def _said(case: dict) -> str:
    r = case["result"]
    text = r.get("answer") or f"[refused: {r.get('reason')}]"
    return " ".join(text.split())[:150]


def compare(a_path: Path, b_path: Path) -> int:
    """Headline side by side, then every case whose outcome flipped between two runs."""
    a_run, a = _load_run(a_path)
    b_run, b = _load_run(b_path)
    if a_run.get("contexts_sha256") != b_run.get("contexts_sha256"):
        print("WARNING: different contexts; the runs did not see the same input")
    print(f"A = {a_path.name} (prompt {a_run['prompt_version']}, {a_run['model']})")
    print(f"B = {b_path.name} (prompt {b_run['prompt_version']}, {b_run['model']})\n")
    print(f"{'headline':30}{'A':>16}{'B':>16}{'B - A':>9}")
    for name in a_run["headline"]:
        ma, mb = a_run["headline"][name], b_run["headline"].get(name)
        delta = (
            f"{mb['value'] - ma['value']:+.3f}"
            if mb and ma["value"] is not None and mb["value"] is not None
            else ""
        )
        print(f"{name:30}{_cell(ma):>16}{_cell(mb) if mb else '-':>16}{delta:>9}")

    shared = sorted(set(a) & set(b))
    fixed = [k for k in shared if not case_ok(a[k]) and case_ok(b[k])]
    broken = [k for k in shared if case_ok(a[k]) and not case_ok(b[k])]
    print(
        f"\n{len(shared)} shared cases: {len(fixed)} fixed, {len(broken)} newly broken"
    )
    for title, keys in (
        ("Fixed (A bad -> B good)", fixed),
        ("Broken (A good -> B bad)", broken),
    ):
        print(f"\n{title}")
        for key in keys:
            print(f"  {key[0]} {key[1]:16} A: {_said(a[key])}")
            print(f"  {'':4} {'':16} B: {_said(b[key])}")
    return 0


def review_sample(lines: list[dict], seed: int = 1) -> list[dict]:
    """15 cases for the manual read: 5 numeric, 5 narrative (gold_distractors / pipeline), then 5
    without the answer (no_gold / pipeline misses and negatives), answered first."""
    rng = random.Random(seed)
    gd = [
        c
        for c in lines
        if c["variant"] == "gold_distractors"
        or (c["variant"] == "pipeline" and c["should_answer"])
    ]
    numeric = [c for c in gd if c["expected_values"]]
    narrative = [c for c in gd if not c["expected_values"]]
    no_gold = sorted(
        (
            c
            for c in lines
            if c["variant"] == "no_gold"
            or (
                c["variant"] == "pipeline"
                and (not c["should_answer"] or c["scores"].get("context_hit") is False)
            )
        ),
        key=lambda c: (
            c["result"]["status"] != "answered"
        ),  # answered (suspicious) first
    )
    return (
        rng.sample(numeric, min(5, len(numeric)))
        + rng.sample(narrative, min(5, len(narrative)))
        + no_gold[:5]
    )


def review_markdown(sample: list[dict]) -> str:
    out = [
        "# Manual read: 15 answers\n",
        "For each: correct? complete? cites the right source?\n",
    ]
    for c in sample:
        r = c["result"]
        said = r.get("answer") or f"[refused: {r.get('reason')}] {r.get('message')}"
        out.append(f"## {c['id']} / {c['variant']} ({c['category']})\n")
        out.append(f"- **Q:** {c['question']}")
        out.append(f"- **Expected:** {c['expected_answer']}")
        out.append(f"- **Got:** {said}")
        cited = {s["alias"] for s in r.get("sources", [])}
        for s in c["context"]:
            mark = "*" if s["alias"] in cited else " "
            out.append(
                f"  - {mark} {s['alias']} grade={s['grade']} {s['chunk_id']} {s['element_orders']}"
            )
        out.append(
            f"- scores: `{json.dumps({k: c['scores'][k] for k in ('numeric_correct', 'false_refusal', 'hallucinated', 'citation_recall')})}`\n"
        )
    return "\n".join(out)


def write_outputs(
    out_dir: Path,
    stem: str,
    run: dict,
    summary: dict,
    lines: list[dict],
    errors: list[dict],
) -> int:
    """Print the report and write the results JSONL, the summary and the review sheet."""
    print_report(summary)
    if errors:
        print(f"\n{len(errors)} LLM errors (excluded from metrics)")
    jsonl = out_dir / "jsonl" / f"{stem}.jsonl"
    summary_dir = out_dir / "summary"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    jsonl.write_text(
        "".join(
            json.dumps(line, ensure_ascii=False) + "\n"
            for line in [{"kind": "summary", **run, **summary}, *lines, *errors]
        ),
        encoding="utf-8",
    )
    (summary_dir / f"{stem}.summary.json").write_text(
        json.dumps({**run, **summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (summary_dir / f"{stem}.review.md").write_text(
        review_markdown(review_sample(lines)), encoding="utf-8"
    )
    print(
        f"\nWrote {jsonl}\n      {summary_dir / (stem + '.summary.json')}\n      {summary_dir / (stem + '.review.md')}"
    )
    return 0


class TimedRetriever:
    """Wraps the retriever to record what it returned and how long it took; adds no logic, so the
    pipeline eval still calls the real ``answer_single_filing``."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.chunks: list[RetrievedChunk] = []
        self.latency_ms = 0.0

    def retrieve(self, query, *, mode, k=10, filters=None) -> list[RetrievedChunk]:
        started = time.perf_counter()
        self.chunks = self.inner.retrieve(query, mode=mode, k=k, filters=filters)
        self.latency_ms = (time.perf_counter() - started) * 1000
        return self.chunks


def run_pipeline(args, records: Sequence[GoldenRecord], settings) -> int:
    """Live retrieval + generation per record: ``answer_single_filing`` on the record's filing."""
    from techfiling.retrieval.retriever import Retriever

    retriever = Retriever.from_settings(settings)
    collection = (
        store.alias_target(retriever.client, retriever.collection)
        or retriever.collection
    )
    timed = TimedRetriever(retriever)
    llm = create_llm(settings=settings)
    # Warm-up, untimed: model loading (reranker, Ollama) would otherwise land in the first case's latency.
    retriever.retrieve("warm-up", mode=POOL_MODE, k=1)
    llm.complete([ChatMessage(role="user", content="Reply with OK.")])
    print(
        f"{len(records)} records (pipeline), context_k={args.context_k}, collection {collection}"
    )
    scored: list[tuple[str, str, CaseScore]] = []
    lines: list[dict] = []
    errors: list[dict] = []
    started = time.perf_counter()
    for n, record in enumerate(records, start=1):
        assert record.doc_id is not None
        try:
            result = answer_single_filing(
                record.query,
                ticker_of(record.doc_id),
                year_of(record.doc_id),
                retriever=timed,
                llm=llm,
                mode=POOL_MODE,
                context_k=args.context_k,
                prompt_version=args.prompt_version,
            )
        except LLMError as e:
            errors.append(
                {
                    "kind": "error",
                    "id": record.id,
                    "variant": "pipeline",
                    "error": str(e),
                }
            )
            print(f"  [{n}/{len(records)}] {record.id}: LLM error {e}")
            continue
        score = score_case(record, result, should_answer=record.answerable)
        score = score.model_copy(
            update=context_scores(
                record, result.context, args.context_k, timed.latency_ms
            )
        )
        facts = gold_facts(record)
        positions = [
            i for i, s in enumerate(result.context, start=1) if matching_items(s, facts)
        ]
        scored.append((record.category, "pipeline", score))
        lines.append(case_line(record, "pipeline", positions, result, score))
        hit = {True: "hit", False: "miss", None: "-"}[score.context_hit]
        print(f"  [{n}/{len(records)}] {record.id} context {hit:4} {_outcome(result)}")

    summary = report(scored, "pipeline")
    run = {
        "date": date.today().isoformat(),
        "step": STEP,
        **git_state(),
        "mode": "pipeline",
        "provider": llm.provider,
        "model": llm.model_name,
        "prompt_version": args.prompt_version,
        "context_k": args.context_k,
        "golden": args.golden.name,
        "golden_sha256": sha16(args.golden),
        "collection": collection,
        "chunk_run": store.collection_metadata(retriever.client, collection)[
            "chunk_run"
        ],
        "retrieval_mode": POOL_MODE,
        "candidate_limit": retriever.candidate_limit,
        "reranker_model": settings.reranker_model,
        "n_cases": len(scored),
        "n_errors": len(errors),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    stem = f"{run['date']}_{STEP}_pipeline" + (f"_{args.tag}" if args.tag else "")
    return write_outputs(args.out_dir, stem, run, summary, lines, errors)


DIAGNOSES = (
    "works",
    "retrieval failure",
    "harder real context",
    "generation failure",
    "pipeline only",
)


def diagnose(isolated_ok: bool, context_hit: bool, pipeline_ok: bool) -> str:
    """Failure attribution for an answerable question (isolated = ``gold_distractors``)."""
    if pipeline_ok:
        return "works" if isolated_ok else "pipeline only"
    if not isolated_ok:
        return "generation failure"
    return "harder real context" if context_hit else "retrieval failure"


def attribute(pipeline_path: Path, isolated_path: Path) -> int:
    """Join a pipeline run with an isolated run by id and say where each failure comes from.
    "ok" = ``case_ok``: for narrative questions that is "answered" until the judge has run."""
    p_run, pipe = _load_run(pipeline_path)
    i_run, iso = _load_run(isolated_path)
    if p_run.get("prompt_version") != i_run.get("prompt_version"):
        print("WARNING: different prompt versions")
    rows: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for (rid, _), case in sorted(pipe.items()):
        iso_case = iso.get((rid, "gold_distractors"))
        if not case["scores"]["should_answer"] or iso_case is None:
            continue
        label = diagnose(
            case_ok(iso_case), bool(case["scores"]["context_hit"]), case_ok(case)
        )
        rows[label].append((rid, case))
    total = sum(len(v) for v in rows.values())
    print(f"P = {pipeline_path.name}\nI = {isolated_path.name} (gold_distractors)\n")
    print(f"{'diagnosis':22}{'all':>6}{'numeric':>9}{'narrative':>11}")
    for label in DIAGNOSES:
        cases = rows.get(label, [])
        numeric = sum(bool(c["expected_values"]) for _, c in cases)
        print(f"{label:22}{len(cases):>6}{numeric:>9}{len(cases) - numeric:>11}")
    print(f"{'total':22}{total:>6}")
    for label in DIAGNOSES[1:]:
        if rows.get(label):
            print(f"\n{label}")
            for rid, case in rows[label]:
                print(
                    f"  {rid} [{case['category']}] context_hit={case['scores']['context_hit']}: {_said(case)}"
                )
    return 0


def main() -> int:
    settings = get_settings()
    ap = argparse.ArgumentParser(
        description="Record the step 1.3 generation eval (isolated or pipeline)"
    )
    ap.add_argument(
        "--mode",
        choices=("isolated", "pipeline"),
        default="isolated",
        help="isolated: frozen contexts x 3 variants; pipeline: live retrieval + generation",
    )
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--contexts", type=Path, default=CONTEXTS_PATH)
    ap.add_argument("--rebuild-contexts", action="store_true")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--ids", nargs="+", help="only these record ids")
    ap.add_argument("--limit", type=int, help="only the first N records")
    ap.add_argument("--context-k", type=int, default=settings.context_k)
    ap.add_argument("--prompt-version", default=settings.prompt_version)
    ap.add_argument("--tag", help="suffix for the results files")
    ap.add_argument(
        "--out-dir",
        type=Path,
        help="default: eval/results/generation_results (isolated), pipeline_results (pipeline)",
    )
    ap.add_argument("--dry-run", action="store_true", help="contexts + counts, no LLM")
    ap.add_argument(
        "--show",
        type=Path,
        metavar="RESULTS_JSONL",
        help="re-print the report of a saved run (and rewrite its summary), no LLM",
    )
    ap.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("A_JSONL", "B_JSONL"),
        help="headline side by side + every case that flipped between two runs, no LLM",
    )
    ap.add_argument(
        "--rescore",
        type=Path,
        metavar="RESULTS_JSONL",
        help="replay validation + policy on the saved answers with the current code, no LLM",
    )
    ap.add_argument(
        "--attribute",
        nargs=2,
        type=Path,
        metavar=("PIPELINE_JSONL", "ISOLATED_JSONL"),
        help="failure attribution: join a pipeline run with an isolated run by id, no LLM",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.show:
        return show(args.show)
    if args.compare:
        return compare(*args.compare)
    if args.rescore:
        return rescore(args.rescore, args.contexts, args.golden, args.tag)
    if args.attribute:
        return attribute(*args.attribute)
    if args.out_dir is None:
        args.out_dir = (
            PIPELINE_RESULTS_DIR if args.mode == "pipeline" else GENERATION_RESULTS_DIR
        )

    records = eval_records(load_goldens(args.golden))
    if args.mode == "pipeline":
        if args.ids:
            records = [r for r in records if r.id in set(args.ids)]
        return run_pipeline(
            args, records[: args.limit] if args.limit else records, settings
        )
    if args.rebuild_contexts or not args.contexts.exists():
        build_all_contexts(records, args.context_k, args.golden, args.contexts)
    header, contexts = load_contexts(args.contexts, args.golden, args.context_k)

    if args.ids:
        records = [r for r in records if r.id in set(args.ids)]
    if args.limit:
        records = records[: args.limit]
    todo = [
        (r, contexts[(r.id, v)])
        for r in records
        for v in args.variants
        if (r.id, v) in contexts
    ]
    print(
        f"{len(records)} records, {len(todo)} cases, context_k={args.context_k}, contexts {sha16(args.contexts)}"
    )
    if args.dry_run:
        gold_missing = [
            c.id for _, c in todo if c.variant != "no_gold" and not c.gold_positions
        ]
        print(f"gold cases without a gold chunk: {gold_missing or 'none'}")
        return 0

    llm = create_llm(settings=settings)
    scored: list[tuple[str, str, CaseScore]] = []
    lines: list[dict] = []
    errors: list[dict] = []
    started = time.perf_counter()
    for n, (record, ctx) in enumerate(todo, start=1):
        filing = FilingRef(
            ticker=ticker_of(record.doc_id),
            fiscal_year=year_of(record.doc_id),
            period_end=ctx.chunks[0].period_end if ctx.chunks else None,
        )
        try:
            result = generate(
                record.query,
                ctx.chunks,
                llm=llm,
                filing=filing,
                context_k=args.context_k,
                prompt_version=args.prompt_version,
            )
        except LLMError as e:
            errors.append(
                {
                    "kind": "error",
                    "id": record.id,
                    "variant": ctx.variant,
                    "error": str(e),
                }
            )
            print(f"  [{n}/{len(todo)}] {record.id} {ctx.variant}: LLM error {e}")
            continue
        score = score_case(record, result, should_answer=SHOULD_ANSWER[ctx.variant])
        scored.append((record.category, ctx.variant, score))
        lines.append(case_line(record, ctx.variant, ctx.gold_positions, result, score))
        print(f"  [{n}/{len(todo)}] {record.id} {ctx.variant:16} {_outcome(result)}")

    summary = report(scored)
    run = {
        "date": date.today().isoformat(),
        "step": STEP,
        **git_state(),
        "mode": "isolated",
        "provider": llm.provider,
        "model": llm.model_name,
        "prompt_version": args.prompt_version,
        "context_k": args.context_k,
        "golden": args.golden.name,
        "golden_sha256": sha16(args.golden),
        "contexts_sha256": sha16(args.contexts),
        "contexts_meta": header,
        "variants": args.variants,
        "n_cases": len(scored),
        "n_errors": len(errors),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    stem = f"{run['date']}_{STEP}_isolated" + (f"_{args.tag}" if args.tag else "")
    return write_outputs(args.out_dir, stem, run, summary, lines, errors)


if __name__ == "__main__":
    raise SystemExit(main())
