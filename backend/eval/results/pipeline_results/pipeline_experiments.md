# Pipeline experiments (step 1.3, live retrieval + generation)

The real `answer_single_filing` per record: the live retriever picks the top 5 in the record's filing,
then the generator answers. Nothing is frozen, so retrieval and generation changes both show up here.
Isolated generator experiments: `../generation_results/generation_experiments.md`.

Files: `jsonl/<date>_1.3_pipeline[_<tag>].jsonl` (summary line + one line per record) and
`summary/<...>.summary.json`.

```powershell
# from backend/; Qdrant + Ollama running
uv run python eval/scripts/record_generation_eval.py --mode pipeline
uv run python eval/scripts/record_generation_eval.py --attribute eval/results/pipeline_results/jsonl/<pipeline>.jsonl eval/results/generation_results/jsonl/<isolated>.jsonl
```

## Reading the attribution table

Each answerable question is run twice: in the isolated eval (`gold_distractors`: the evidence is
guaranteed in the context) and in the pipeline (whatever the retriever found). Comparing the two says
where a failure comes from. "OK" = answered, and numerically correct when the question has
`expected_values`; for narrative questions it only means "answered" until the judge scores correctness.

| Diagnosis | Isolated OK? | Answer chunk retrieved? | Pipeline OK? | Meaning | Fix in |
|---|---|---|---|---|---|
| works | yes | any | yes | the system answers it | - |
| retrieval failure | yes | no | no | the generator could answer, but retrieval didn't bring the answer | retriever |
| harder real context | yes | yes | no | answer chunk there, but the live context is worse than the isolated one (a supporting fact missing, other near-misses, order) | retrieval of supporting facts, `context_k` |
| generation failure | no | any | no | wrong even with the evidence guaranteed | prompt, validator, model |
| pipeline only | no | any | yes | fails isolated, works live (a different context happened to help) | read by hand |

Columns `numeric` / `narrative` split each row by whether the question has `expected_values`.

Setup: same model and golden; retriever `hybrid_rerank` (ettin reranker, 30 candidates), top 5 from the
record's filing, collection `techfiling_2026-12-12_17-06-00_..._bm25`. 73 cases: 69 single_doc + 4
negatives. Attribution: `--attribute <pipeline> <isolated v2 rescored>`.

## P1. Pipeline baseline, prompt v2
- **Result:** context hit 1.000 (n=69), context recall 0.808, context MRR 0.920; end-to-end numeric
  correct 0.733 (22/30); false refusal 0.072 (5/69); hallucination on negatives 0.000 (n=4); citation
  recall 0.842; latency p50 / p95: retrieval 0.83 / 1.44 s, LLM 3.9 / 6.9 s, total 4.8 / 8.1 s.
- **Attribution (69 answerable):** works 59 (22 numeric, 37 narrative = answered, judge pending);
  retrieval failure 0; harder real context 2 (q045, q059: cross_section, a supporting fact missing
  from the live top 5, context recall 0.5 / 0.8); generation failure 7 (q009, q020, q044, q070
  unverified; q041 rounding; q054, q069 wrong values); pipeline only 1 (q072).
- **What happened:** retrieval is not the bottleneck at k=5: the answer chunk is always there. The
  remaining losses are generation (wrong row / derived numbers / incomplete citations) and, for
  multi-fact questions, supporting facts below rank 5. Next levers: row/column-level numeric checks,
  derived numbers computed in code, and context recall for cross_section (k or per-fact retrieval).
- **File:** `2026-12-23_1.3_pipeline`.
