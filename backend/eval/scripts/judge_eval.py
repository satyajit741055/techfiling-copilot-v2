# /// script
# requires-python = ">=3.13"
# dependencies = ["deepeval>=4.3.7,<4.4"]
# ///
"""LLM-as-judge for a saved generation results file (step 1.3, eval 4). Never regenerates answers.

Reads ``eval/results/{generation,pipeline}_results/jsonl/<run>.jsonl`` and judges the *answered* cases
on exactly the text code already scored:
- ``faithfulness``: every claim in the answer is supported by the chunks the generator saw;
- ``answer_relevancy``: the answer addresses the question;
- ``correctness`` (GEval): the answer agrees with the golden ``expected_answer``;
- ``contextual_relevancy`` (``--contextual-relevancy``, optional): the chunks are relevant to the question.
Refusals are not judged: code already scores them (false refusal / hallucination rate).

The summary adds two numbers code alone can't give:
- **end-to-end correct rate** over answerable cases: ``numeric_correct`` (code) when the record has
  ``expected_values``, else answered and judge correctness >= threshold; a refusal counts as wrong;
- **judge vs code agreement** on numeric questions: judge correctness >= threshold vs ``numeric_correct``.
  Low agreement means the judge can't be trusted on numbers.

DeepEval runs in its own environment (inline metadata above), not the project's: it pins ``click<8.4``,
which would downgrade transformers / huggingface-hub for the retriever. So this file imports only the
standard library at module level, and deepeval inside ``build_metrics``.

Usage (from backend/; ``--system-certs`` on the corporate network):
    uv run --system-certs eval/scripts/judge_eval.py <results>.jsonl --limit 5        # smoke, OpenAI
    uv run --system-certs eval/scripts/judge_eval.py <results>.jsonl                  # all answered cases
    uv run --system-certs eval/scripts/judge_eval.py <results>.jsonl --judge-provider ollama \\
        --judge-model qwen2.5-7b-instruct:latest --limit 3                               # plumbing test only
OpenAI key: ``OPENAI_API_KEY`` from the environment or the repo's ``.env``. Writes
``<run>.judged.jsonl`` next to the results file and ``summary/<run>.judged.summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
THRESHOLD = 0.7
ANSWERABLE_VARIANTS = ("gold", "gold_distractors", "pipeline")
METRICS = ("faithfulness", "answer_relevancy", "correctness", "contextual_relevancy")
CORRECTNESS_STEPS = [
    "Compare the facts in 'actual output' with 'expected output', the reference answer taken from the filing.",
    "Numbers must agree with the expected output after rounding to the precision shown "
    "(e.g. $18.8 billion equals $18,761 million). A wrong number, period, segment or company is a serious error.",
    "Penalise parts of the expected output that are missing from the actual output.",
    "Do not penalise extra correct detail, different wording or a different order.",
    "Ignore citations, source ids and formatting.",
]


# --- pure helpers (tested without deepeval) -------------------------------------------------------


def load_run(path: Path) -> tuple[dict, list[dict]]:
    lines = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    return lines[0], [line for line in lines if line["kind"] == "case"]


def select_cases(
    cases: Sequence[dict],
    *,
    variants: Iterable[str] | None = None,
    ids: Iterable[str] | None = None,
    include_unanswerable: bool = False,
    limit: int | None = None,
) -> list[dict]:
    """Answered cases to judge. Unanswerable ones (no_gold, negatives) only on request: an answer
    there is already a hallucination by code; the judge would only add faithfulness."""
    wanted_variants, wanted_ids = set(variants or []), set(ids or [])
    selected = [
        c
        for c in cases
        if c["result"]["status"] == "answered"
        and (c["should_answer"] or include_unanswerable)
        and (not wanted_variants or c["variant"] in wanted_variants)
        and (not wanted_ids or c["id"] in wanted_ids)
    ]
    return selected[:limit] if limit else selected


def llm_test_case_fields(case: dict) -> dict:
    """``LLMTestCase`` arguments: question, the answer code scored, the golden answer and every
    chunk the generator saw (in prompt order)."""
    return {
        "input": case["question"],
        "actual_output": case["result"]["answer"],
        "expected_output": case["expected_answer"],
        "retrieval_context": [s["text"] for s in case["context"]],
    }


def _rate(values: Sequence[bool]) -> dict:
    return {
        "value": round(sum(values) / len(values), 4) if values else None,
        "n": len(values),
    }


def _mean(values: Sequence[float]) -> dict:
    return {
        "value": round(sum(values) / len(values), 4) if values else None,
        "n": len(values),
    }


def metric_summary(judged: Sequence[dict], threshold: float = THRESHOLD) -> dict:
    """Mean score and pass rate (score >= threshold) per metric, over the cases it was scored on."""
    out = {}
    for name in METRICS:
        scores = [
            j["judge"][name]["score"]
            for j in judged
            if j["judge"].get(name, {}).get("score") is not None
        ]
        if scores:
            out[name] = {
                "mean": _mean(scores),
                "pass_rate": _rate([s >= threshold for s in scores]),
            }
    return out


def end_to_end_correct(
    case: dict, judged: dict | None, threshold: float = THRESHOLD
) -> bool | None:
    """One verdict per answerable case: code for numeric questions, the judge for the others.
    None when a narrative answer hasn't been judged (yet)."""
    if not case["should_answer"]:
        return None
    if case["expected_values"]:
        return bool(case["scores"]["numeric_correct"])
    if case["result"]["status"] != "answered":
        return False
    score = (judged or {}).get("judge", {}).get("correctness", {}).get("score")
    return None if score is None else score >= threshold


def agreement(judged: Sequence[dict], threshold: float = THRESHOLD) -> dict:
    """Judge correctness vs code numeric correctness, on judged cases with expected values."""
    pairs = [
        (j["numeric_correct"], j["judge"]["correctness"]["score"] >= threshold)
        for j in judged
        if j["numeric_correct"] is not None
        and j["judge"].get("correctness", {}).get("score") is not None
    ]
    cells = defaultdict(int)
    for code, judge in pairs:
        cells[
            f"code_{'ok' if code else 'wrong'}__judge_{'ok' if judge else 'wrong'}"
        ] += 1
    return {
        "agreement": _rate([c == j for c, j in pairs]),
        **dict(sorted(cells.items())),
    }


def summarize(
    all_cases: Sequence[dict], judged: Sequence[dict], threshold: float = THRESHOLD
) -> dict:
    """Overall and per-variant judge metrics, agreement, and end-to-end correct rate."""
    by_key = {(j["id"], j["variant"]): j for j in judged}
    variants = sorted({c["variant"] for c in all_cases})
    e2e: dict[str, list[bool | None]] = defaultdict(list)
    for c in all_cases:
        if c["variant"] in ANSWERABLE_VARIANTS:
            e2e[c["variant"]].append(
                end_to_end_correct(c, by_key.get((c["id"], c["variant"])), threshold)
            )
    return {
        "threshold": threshold,
        "overall": metric_summary(judged, threshold),
        "by_variant": {
            v: metric_summary([j for j in judged if j["variant"] == v], threshold)
            for v in variants
            if any(j["variant"] == v for j in judged)
        },
        "judge_vs_code_numeric": agreement(judged, threshold),
        "end_to_end_correct": {
            v: {
                **_rate([x for x in values if x is not None]),
                "not_judged": sum(x is None for x in values),
            }
            for v, values in e2e.items()
        },
    }


def read_env_key(name: str, env_file: Path) -> str | None:
    """``name`` from the environment, else from a ``KEY=value`` line in ``env_file``. Never logged."""
    if value := os.environ.get(name):
        return value
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() == name and value.strip():
                return value.strip().strip("'\"")
    return None


# --- judging (needs deepeval) ---------------------------------------------------------------------


def build_judge(
    provider: str, model: str, cost_in: float | None, cost_out: float | None
):
    """DeepEval's OpenAI model; for ``ollama`` the same client on Ollama's OpenAI-compatible API
    (free, so cost 0; for plumbing tests only: a 7B model judging its own answers proves little)."""
    from deepeval.models import OpenAIModel

    if provider == "ollama":
        return OpenAIModel(
            model=model,
            api_key="ollama",
            base_url=os.environ.get("OLLAMA_OPENAI_URL", "http://localhost:11434/v1"),
            temperature=0,
            cost_per_input_token=0.0,
            cost_per_output_token=0.0,
        )
    key = read_env_key("OPENAI_API_KEY", REPO_ROOT / ".env")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (environment or .env)")
    return OpenAIModel(
        model=model,
        api_key=key,
        temperature=0,
        cost_per_input_token=cost_in,
        cost_per_output_token=cost_out,
    )


def build_metrics(judge, *, contextual_relevancy: bool) -> dict:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import SingleTurnParams

    common = {"model": judge, "threshold": THRESHOLD, "async_mode": False}
    metrics = {
        "faithfulness": FaithfulnessMetric(**common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "correctness": GEval(
            name="Correctness",
            evaluation_steps=CORRECTNESS_STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            **common,
        ),
    }
    if contextual_relevancy:
        metrics["contextual_relevancy"] = ContextualRelevancyMetric(**common)
    return metrics


def judge_case(case: dict, metrics: dict) -> dict:
    """Run every metric on one case; a metric that errors is recorded, not fatal."""
    from deepeval.test_case import LLMTestCase

    test_case = LLMTestCase(**llm_test_case_fields(case))
    applicable = (
        metrics if case["should_answer"] else {"faithfulness": metrics["faithfulness"]}
    )
    scores, cost = {}, 0.0
    for name, metric in applicable.items():
        try:
            metric.measure(test_case)
            scores[name] = {"score": metric.score, "reason": metric.reason}
            cost += metric.evaluation_cost or 0.0
        except Exception as e:  # noqa: BLE001 - one bad judge call must not lose the run
            scores[name] = {"score": None, "error": f"{type(e).__name__}: {e}"}
    return {
        "kind": "judged",
        "id": case["id"],
        "variant": case["variant"],
        "category": case["category"],
        "has_expected_values": bool(case["expected_values"]),
        "numeric_correct": case["scores"]["numeric_correct"],
        "judge": scores,
        "cost_usd": round(cost, 6),
    }


def print_summary(summary: dict) -> None:
    print(f"\nJudge metrics (mean / pass rate at {summary['threshold']})")
    for name, m in summary["overall"].items():
        print(
            f"  {name:22} mean {m['mean']['value']:.3f}  pass {m['pass_rate']['value']:.3f}  (n={m['mean']['n']})"
        )
    a = summary["judge_vs_code_numeric"]
    print(f"\nJudge vs code on numeric questions: agreement {a['agreement']}")
    for k, v in a.items():
        if k != "agreement":
            print(f"  {k}: {v}")
    print(
        "\nEnd-to-end correct (code for numeric, judge for narrative; refusal = wrong)"
    )
    for v, m in summary["end_to_end_correct"].items():
        print(f"  {v:18} {m['value']} (n={m['n']}, not judged {m['not_judged']})")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="LLM-as-judge (DeepEval) over a saved results file"
    )
    ap.add_argument("results", type=Path, help="results .jsonl (isolated or pipeline)")
    ap.add_argument("--judge-provider", choices=("openai", "ollama"), default="openai")
    ap.add_argument("--judge-model", default="gpt-6-luna")
    ap.add_argument(
        "--cost-in",
        type=float,
        help="USD per input token, for models DeepEval doesn't price",
    )
    ap.add_argument("--cost-out", type=float, help="USD per output token")
    ap.add_argument("--variants", nargs="+", help="only these variants")
    ap.add_argument("--ids", nargs="+", help="only these record ids")
    ap.add_argument("--limit", type=int, help="only the first N selected cases")
    ap.add_argument(
        "--include-unanswerable",
        action="store_true",
        help="also faithfulness on answered no_gold / negatives",
    )
    ap.add_argument(
        "--contextual-relevancy",
        action="store_true",
        help="also ContextualRelevancyMetric",
    )
    ap.add_argument("--tag", help="suffix for the output files")
    args = ap.parse_args()
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

    import deepeval

    run, cases = load_run(args.results)
    todo = select_cases(
        cases,
        variants=args.variants,
        ids=args.ids,
        include_unanswerable=args.include_unanswerable,
        limit=args.limit,
    )
    print(
        f"{args.results.name}: {len(cases)} cases, judging {len(todo)} answered with {args.judge_provider}/{args.judge_model}"
    )
    judge = build_judge(
        args.judge_provider, args.judge_model, args.cost_in, args.cost_out
    )
    metrics = build_metrics(judge, contextual_relevancy=args.contextual_relevancy)

    started = time.perf_counter()
    judged = []
    for n, case in enumerate(todo, start=1):
        line = judge_case(case, metrics)
        judged.append(line)
        brief = " ".join(
            f"{k}={v['score']:.2f}" if v.get("score") is not None else f"{k}=ERR"
            for k, v in line["judge"].items()
        )
        print(f"  [{n}/{len(todo)}] {case['id']} {case['variant']:16} {brief}")

    summary = summarize(cases, judged)
    meta = {
        "kind": "summary",
        "date": date.today().isoformat(),
        "source": args.results.name,
        "source_mode": run.get("mode"),
        "source_prompt_version": run.get("prompt_version"),
        "source_model": run.get("model"),
        "judge_provider": args.judge_provider,
        "judge_model": args.judge_model,
        "deepeval_version": deepeval.__version__,
        "correctness_steps": CORRECTNESS_STEPS,
        "selection": {
            "variants": args.variants,
            "ids": args.ids,
            "limit": args.limit,
            "include_unanswerable": args.include_unanswerable,
        },
        "n_judged": len(judged),
        "cost_usd": round(sum(j["cost_usd"] for j in judged), 4),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    print_summary(summary)
    stem = f"{args.results.stem}.judged" + (f"_{args.tag}" if args.tag else "")
    out = args.results.parent / f"{stem}.jsonl"
    out.write_text(
        "".join(
            json.dumps(x, ensure_ascii=False) + "\n"
            for x in [{**meta, **summary}, *judged]
        ),
        encoding="utf-8",
    )
    summary_path = args.results.parent.parent / "summary" / f"{stem}.summary.json"
    summary_path.write_text(
        json.dumps({**meta, **summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nCost ${meta['cost_usd']} | wrote {out}\n      {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
