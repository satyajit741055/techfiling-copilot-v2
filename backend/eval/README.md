# Eval

How the evals in this folder work. Golden data and labelling rules: `golden/README.md`.

## Generation eval, isolated (step 1.3)

The generator on frozen contexts: `golden.jsonl` single_doc records x 3 variants (`gold`,
`gold_distractors`, `no_gold`) + negatives scoped to one filing = 211 cases. Design and metric
definitions: `docs/notes/1.3_eval_strategy.md`.

```powershell
# from backend/; Ollama running; Qdrant only when the contexts are (re)built
uv run python eval/scripts/record_generation_eval.py --dry-run           # build/check contexts, no LLM
uv run python eval/scripts/record_generation_eval.py                      # full run
uv run python eval/scripts/record_generation_eval.py --limit 5 --tag smoke
uv run python eval/scripts/record_generation_eval.py --prompt-version v2 --tag prompt_v2
uv run python eval/scripts/record_generation_eval.py --show eval/results/generation_results/jsonl/<file>.jsonl
uv run python eval/scripts/record_generation_eval.py --compare <a>.jsonl <b>.jsonl   # headline + flipped cases
uv run python eval/scripts/record_generation_eval.py --rescore <file>.jsonl          # after a validator change, no LLM
uv run python eval/scripts/record_generation_eval.py --mode pipeline                  # live retrieval + generation (Qdrant + Ollama)
uv run python eval/scripts/record_generation_eval.py --attribute eval/results/pipeline_results/jsonl/<pipeline>.jsonl eval/results/generation_results/jsonl/<isolated>.jsonl   # retrieval vs generation failures
```

| File | What |
|---|---|
| `golden/generation_contexts.jsonl` | Frozen contexts (built once; `--rebuild-contexts`; refused if golden or context_k changed) |
| `scripts/generation_metrics.py` | Pure scoring: per-case scores, `{value, n}` aggregates |
| `scripts/record_generation_eval.py` | Runner: isolated and pipeline modes, `--show`, `--compare`, `--rescore`, `--attribute` |
| `results/generation_results/jsonl/<date>_1.3_isolated[_tag].jsonl` | One `summary` line + one self-contained `case` line per (record, variant) |
| `results/pipeline_results/jsonl/<date>_1.3_pipeline[_tag].jsonl` (+ `summary/`) | Pipeline run: one `case` line per record, `variant = "pipeline"`, with context scores |
| `results/pipeline_results/pipeline_experiments.md` | Pipeline experiment log + how to read the attribution table |
| `results/generation_results/jsonl/<...>_rescored.jsonl` | Same run re-scored with the current validator (`rescored` block names the code version) |
| `results/generation_results/summary/<...>.summary.json` | `headline`, `overall`, `by_variant`, `by_category` |
| `results/generation_results/summary/<...>.review.md` | 15 cases for the manual read |
| `results/generation_results/generation_experiments.md` | Experiment log: one change per entry, verdicts |

Reading the report: `headline` holds the numbers to quote (numeric correctness and false refusals on
`gold_distractors`, hallucination on `no_gold`, citation recall, the `gold` ceiling). `overall` pools
every case; each metric counts only the cases it applies to, and its `n` says how many.

## Retrieval eval (step 1.2)

Scores each retrieval mode (`dense`, `sparse`, `hybrid`, `hybrid_rerank`) on
`golden/golden.jsonl` (105 records: 99 scored, 6 negatives run but not scored).

```powershell
# from backend/, alias pointing at a dense + BM25 collection
uv run python eval/scripts/record_retrieval_eval.py                      # all modes, writes results
uv run python eval/scripts/record_retrieval_eval.py --modes hybrid --dry-run
uv run python eval/scripts/record_retrieval_eval.py --candidate-limit 20 --tag cand20
$env:RERANKER_MODEL = "BAAI/bge-reranker-base"; uv run python eval/scripts/record_retrieval_eval.py --modes hybrid_rerank --tag rerank_bge_base; Remove-Item Env:RERANKER_MODEL
```

Defaults come from settings: `RERANKER_MODEL` and `RETRIEVAL_CANDIDATE_LIMIT` (see the reranker
decision below). Every experiment so far, with hypothesis and result:
`results/retrieval_results/retrieval_experiments.md`.

| File | What |
|---|---|
| `scripts/retrieval_metrics.py` | Pure scoring: matching, hit, MRR, recall, nDCG, precision; grouped records |
| `scripts/record_retrieval_eval.py` | Runs the retriever per record and mode, aggregates, prints, writes results |
| `results/retrieval_results/summary/<date>_1.2[_tag].summary.json` | Readable report per mode: `overall` (k=5), `metrics_by_k`, `metrics_by_category`, `metrics_by_difficulty`, `metrics_by_scope_type`, `metrics_by_doc`, each at k = 1, 3, 5, 10 |
| `results/retrieval_results/jsonl/<date>_1.2[_tag].jsonl` | Step record: one `summary` line per mode + one `query` line per mode and record (metrics per k, `first_answer_rank`, top 10 chunks with their golden grade) |

### Metrics

- A chunk matches a relevant item if it is from the item's filing and shares an element order.
  Each item is credited once (a second copy of a fact adds nothing).
- `hit_rate` / `mrr`: an answer-bearing (grade 3) chunk in the top k / 1 over its rank.
- `recall` / `ndcg`: every labelled item (grades 1-3); nDCG gain is `2^grade - 1`.
- `precision`: share of returned chunks that match any item.
- Grouped records: one search per group, scored per group and averaged; a hit needs every group.
- Every k is a slice of one search at k=10 (candidate limits don't depend on k).
- `filter_violations` must be 0. With about 100 queries, one query moves a metric by about 1 point.

### Decision: deterministic tie-break in hybrid search

**Problem.** Two runs of the same eval on the same index gave different hybrid numbers
(MRR@10 0.754 vs 0.770, nDCG@10 0.739 vs 0.748); dense, sparse and hybrid_rerank were identical.

**Cause.** Qdrant's RRF score is `1/(2 + dense_rank) + 1/(2 + bm25_rank)` (0-based ranks). Swapped
ranks give exactly the same score: dense #1 / BM25 #3 ties with dense #3 / BM25 #1. 38 of 89
flat queries had ties in their hybrid top 10. Qdrant does not fix the order of tied results, so
it can change between runs (for example after segment optimisation). The reranker re-scores
every candidate, which is why `hybrid_rerank` was stable.

**Why it matters.** A ±1.5 point swing with no code change is as large as the effects we test
(chunk size, RRF settings, reranker). Comparisons need the same input to give the same number.

**Change** (`retrieval/search.py`, `search_hybrid`):
- Sort the fused results by RRF score, then **dense (cosine) score**, then `chunk_id`.
- Fetch `TIE_FETCH_EXTRA` (10) extra results so ties at the cut-off are sorted before cutting.
- Dense scores come from one extra dense query over the same scope (about 10-20 ms). A chunk
  found only by BM25 has no dense score and loses ties to chunks both branches found.

**Why dense score and not `chunk_id` alone.** `chunk_id` (`AAPL_10-K_2021_c0138`) sorts by
company, year and position in the filing, so it would favour AAPL over TSLA, 2021 over 2025 and
early sections over late ones. That bias also shifts when the chunking changes, so it could leak
into chunk-size comparisons. Dense score is content-based: on a tie, the chunk closer in meaning
wins, and the rule means the same thing for any chunking. `chunk_id` stays as the last key only
for the (practically impossible) case of equal cosine scores.

**Effect.** Hybrid now ranks the same on every run (verified: two full runs, all modes, every
metric and every query's top 10 identical). Hybrid numbers moved slightly because ties now go
to the semantically closer chunk (MRR@10 0.762, between the two earlier random results).
Recorded in each result's config as `tie_break`. Test:
`tests/test_retriever.py::test_hybrid_breaks_rrf_ties_by_dense_score_not_chunk_id`.

### Decision: reranker and candidate limit

**Chosen:** `cross-encoder/ettin-reranker-150m-v1`, reranking the top **30** hybrid candidates
(`RERANKER_MODEL`, `RETRIEVAL_CANDIDATE_LIMIT`; the limit is also the hybrid prefetch per branch).

| hybrid + rerank | Hit@1 | Hit@5 | MRR@10 | R@5 | R@10 | p50 ms (GPU) |
|---|---|---|---|---|---|---|
| no rerank | 0.616 | 0.859 | 0.762 | 0.744 | 0.868 | 29 |
| MiniLM-L6, 50 cand | 0.586 | 0.909 | 0.739 | 0.691 | 0.850 | 208 |
| bge-reranker-base, 50 cand | 0.636 | 0.899 | 0.773 | 0.738 | 0.856 | 1,276 |
| ettin-150m, 50 cand | 0.818 | 0.980 | 0.917 | 0.838 | 0.940 | 1,761 |
| **ettin-150m, 30 cand** | 0.808 | 0.970 | 0.907 | 0.835 | 0.919 | 955 |

**Why ettin:** the only reranker that beats plain hybrid on every metric, by far more than noise
(MRR@10 +14.5, Recall@5 +9.1), and the only one that improves tables (R@5 0.672 → 0.869). The
smaller rerankers lift Hit@5 but lose evidence and tables.

**Why 30 candidates:** equal to 50 on every @5 metric at about half the latency (latency grows
about 34 ms per candidate). 50 only wins Recall@10. Tables need at least 30 (their answers sit
around hybrid ranks 21-30).

**Caveats:** p50 about 1 s on a laptop GPU; CPU (Phase 4) not measured yet. Revisit once 1.3
fixes how many chunks the LLM gets (k=10 would favour 50 candidates). Full log:
`results/retrieval_results/retrieval_experiments.md`.

## LLM judge (DeepEval, step 1.3 eval 4)

`scripts/judge_eval.py` judges the **answered** cases of a saved results file (isolated or pipeline). It
never regenerates answers, so it scores exactly what code scored. Metrics: faithfulness, answer
relevancy, correctness (GEval vs `expected_answer`), optionally contextual relevancy. The summary adds
end-to-end correct rate (code for numeric questions, judge for narrative ones) and judge-vs-code
agreement on numeric questions.

DeepEval runs in its **own environment** from the script's inline metadata (PEP 723), not the project's:
its `click<8.4` pin would downgrade transformers / huggingface-hub used by the retriever.

```powershell
# from backend/; OPENAI_API_KEY in the environment or the repo .env
uv run --system-certs eval/scripts/judge_eval.py eval/results/pipeline_results/jsonl/<run>.jsonl --limit 5   # smoke + cost check
uv run --system-certs eval/scripts/judge_eval.py eval/results/pipeline_results/jsonl/<run>.jsonl            # all answered cases
uv run --system-certs eval/scripts/judge_eval.py eval/results/generation_results/jsonl/<run>.jsonl --variants gold_distractors
# a model DeepEval doesn't price: --judge-model <name> --cost-in <usd/token> --cost-out <usd/token>
# plumbing test without OpenAI (proves nothing about quality):
uv run --system-certs eval/scripts/judge_eval.py <run>.jsonl --judge-provider ollama --judge-model qwen2.5-7b-instruct:latest --limit 2
```

Writes `<run>.judged[_tag].jsonl` next to the results file and `summary/<run>.judged[_tag].summary.json`
(judge model, DeepEval version, GEval steps, cost). Compare judge results only with the same judge model.
Read about 10 verdicts by hand before trusting the averages.

