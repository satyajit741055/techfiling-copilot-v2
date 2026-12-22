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

Writes to eval/results/generation_results/:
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

from generation_metrics import CaseScore, gold_facts, score_case, summarize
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
from techfiling.generation.generator import finalize, generate
from techfiling.generation.models import (
    Answered,
    FilingRef,
    generation_result_adapter,
)
from techfiling.model_runtime.factory import create_llm
from techfiling.model_runtime.types import LLMError
from techfiling.retrieval.models import RetrievalFilter, RetrievedChunk
from techfiling.vector_store import qdrant as store

STEP = "1.3"
GENERATION_RESULTS_DIR = RESULTS_DIR / "generation_results"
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
    record: GoldenRecord, ctx: FrozenContext, result, score: CaseScore
) -> dict:
    return {
        "kind": "case",
        "id": record.id,
        "variant": ctx.variant,
        "category": record.category,
        "difficulty": record.difficulty,
        "doc_id": record.doc_id,
        "question": record.query,
        "expected_answer": record.expected_answer,
        "expected_values": [v.model_dump() for v in record.expected_values],
        "answerable": record.answerable,
        "should_answer": SHOULD_ANSWER[ctx.variant],
        "gold_positions": ctx.gold_positions,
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


HEADLINE = {
    # name: (variant, metric). The realistic variant for quality, no_gold for hallucination.
    "numeric_correctness": ("gold_distractors", "numeric_correctness"),
    "hallucination_rate": ("no_gold", "hallucination_rate"),
    "false_refusal_rate": ("gold_distractors", "false_refusal_rate"),
    "citation_recall": ("gold_distractors", "citation_recall"),
    "numeric_correctness_ceiling": ("gold", "numeric_correctness"),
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


def report(rows: Sequence[tuple[str, str, CaseScore]]) -> dict:
    """``rows`` = (category, variant, score). Overall pools every case: each metric only counts the
    cases it applies to (numeric correctness: answerable variants; hallucination: no_gold; ...)."""
    by_variant: dict[str, list[CaseScore]] = defaultdict(list)
    by_category: dict[str, dict[str, list[CaseScore]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for category, variant, score in rows:
        by_variant[variant].append(score)
        by_category[variant][category].append(score)
    variants = {v: summarize(by_variant[v]) for v in VARIANTS if by_variant[v]}
    return {
        "headline": {
            name: {"variant": v, **variants[v][metric]}
            for name, (v, metric) in HEADLINE.items()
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
    columns = ["overall", *summary["by_variant"]]
    print(f"{'metric':30}" + "".join(f"{c:>20}" for c in columns))
    for key, label in METRICS:
        cells = [_cell(overall[key])] + [
            _cell(summary["by_variant"][v][key]) for v in summary["by_variant"]
        ]
        print(f"{label:30}" + "".join(f"{c:>20}" for c in cells))
    print(
        f"{'LLM latency p50 / p95 ms':30}"
        + "".join(
            f"{str(s['llm_latency_ms_p50']) + ' / ' + str(s['llm_latency_ms_p95']):>20}"
            for s in [overall, *summary["by_variant"].values()]
        )
    )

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
    summary = report(rows)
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


def rescore(jsonl: Path, contexts_path: Path, golden: Path) -> int:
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
        out_lines.append(case_line(record, ctx, result, score))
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
    stem = f"{jsonl.stem}_rescored"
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
    return {**lines[0], **report(rows)}, cases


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
    """15 cases for the manual read: 5 numeric, 5 narrative (gold_distractors), 5 no_gold."""
    rng = random.Random(seed)
    gd = [c for c in lines if c["variant"] == "gold_distractors"]
    numeric = [c for c in gd if c["expected_values"]]
    narrative = [c for c in gd if not c["expected_values"]]
    no_gold = sorted(
        (c for c in lines if c["variant"] == "no_gold"),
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


def main() -> int:
    settings = get_settings()
    ap = argparse.ArgumentParser(
        description="Record the step 1.3 isolated generation eval"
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
    ap.add_argument("--out-dir", type=Path, default=GENERATION_RESULTS_DIR)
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
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.show:
        return show(args.show)
    if args.compare:
        return compare(*args.compare)
    if args.rescore:
        return rescore(args.rescore, args.contexts, args.golden)

    records = eval_records(load_goldens(args.golden))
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
        lines.append(case_line(record, ctx, result, score))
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
    print_report(summary)
    if errors:
        print(f"\n{len(errors)} LLM errors (excluded from metrics)")

    stem = f"{run['date']}_{STEP}_isolated" + (f"_{args.tag}" if args.tag else "")
    jsonl = args.out_dir / "jsonl" / f"{stem}.jsonl"
    summary_dir = args.out_dir / "summary"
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


if __name__ == "__main__":
    raise SystemExit(main())
