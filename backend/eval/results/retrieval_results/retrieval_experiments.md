# Retrieval experiments (step 1.2)

From the first baseline to the chosen configuration, one change at a time. Each entry has the
hypothesis, what changed, the result and what we concluded. Add new experiments at the end with
the template at the bottom.

Files: `summary/<date>_1.2[_<tag>].summary.json` (readable report) and
`jsonl/<date>_1.2[_<tag>].jsonl` (step record + one line per query with its top 10 and grades).
How the eval works: `backend/eval/README.md`.

## Fixed setup (all experiments below)

| | |
|---|---|
| Collection | `techfiling_2026-12-12_17-06-00_BAAI_bge-base-en-v1_5_Qdrant_bm25` (7,556 chunks, 15 filings) |
| Chunk run | `2026-12-12_17-06-00` |
| Dense | `BAAI/bge-base-en-v1.5`, 768-d, cosine, query prefix |
| Sparse | fastembed `Qdrant/bm25` on `embed_text` (breadcrumb + text), `avg_len` 87.99, Qdrant IDF |
| Fusion | Qdrant RRF (default k=2), deterministic tie-break (E4) |
| Golden | `golden_retriever.jsonl` (since renamed `golden.jsonl`), 105 records: 99 scored, 6 negatives run but not scored |
| Hardware | Laptop GPU (NVIDIA RTX PRO 2000), Qdrant 1.20 in Podman |
| Code | base commit `c5768d8` plus the uncommitted 1.2 work (`git_dirty: true` in every file) |

**Reading the numbers.** 99 queries: one query moves an overall metric by about 1 point, so
treat gaps under about 3 points as noise. Slices are small (n = 3 to 26): read them as hints.
Hit@k and MRR count the answer (grade 3); Recall and nDCG count all labelled evidence.

## Summary

| # | Config | Hit@1 | Hit@5 | MRR@10 | R@5 | R@10 | nDCG@10 | p50 ms | p95 ms | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | dense | 0.535 | 0.808 | 0.683 | 0.676 | 0.824 | 0.666 | 24 | 70 | baseline |
| E2 | BM25 | 0.545 | 0.838 | 0.698 | 0.679 | 0.802 | 0.691 | 7 | 26 | same level, different failures |
| E3 | hybrid RRF (prefetch 50) | 0.616 | 0.859 | 0.762 | 0.744 | 0.868 | 0.744 | 29 | 97 | better than both |
| E4 | + deterministic tie-break | | | | | | | | | reproducibility fix (in all rows) |
| E5 | + rerank MiniLM-L6, 50 cand | 0.586 | 0.909 | 0.739 | 0.691 | 0.850 | 0.720 | 208 | 625 | worse than hybrid except Hit@5 |
| E6 | + rerank MiniLM-L12, 50 cand | 0.596 | 0.879 | 0.753 | 0.710 | 0.855 | 0.736 | 377 | 1,094 | no gain |
| E7 | + rerank bge-reranker-base, 50 cand | 0.636 | 0.899 | 0.773 | 0.738 | 0.856 | 0.745 | 1,276 | 4,404 | ≈ hybrid at 40x cost |
| E8 | + rerank ettin-150m, 50 cand | 0.818 | 0.980 | 0.917 | 0.838 | 0.940 | 0.867 | 1,761 | 5,953 | big win, slow |
| E9 | ettin, 10 cand | 0.788 | 0.939 | 0.885 | 0.804 | 0.867 | 0.827 | 340 | 1,270 | |
| E9 | ettin, 20 cand | 0.818 | 0.960 | 0.903 | 0.817 | 0.894 | 0.846 | 671 | 2,151 | |
| E9 | **ettin, 30 cand** | 0.808 | 0.970 | 0.907 | 0.835 | 0.919 | 0.856 | 955 | 3,561 | **chosen** |
| F | default run: ettin, 30 cand | 0.808 | 0.970 | 0.907 | 0.835 | 0.919 | 0.856 | 769 | 3,276 | reproduces E9-30 |

Chosen configuration: **hybrid RRF + `cross-encoder/ettin-reranker-150m-v1`, 30 candidates**
(`RERANKER_MODEL`, `RETRIEVAL_CANDIDATE_LIMIT`). From E1 to F: Hit@1 +27 points, MRR@10 +22,
Recall@5 +16, Recall@10 +10, at about 30x the latency of dense on GPU.

Recall@5 by category, for the configs that matter:

| category (n) | E1 dense | E2 BM25 | E3 hybrid | E5 MiniLM-L6 | E8 ettin-50 | F ettin-30 |
|---|---|---|---|---|---|---|
| exact_numeric (26) | 0.701 | 0.730 | 0.717 | 0.795 | 0.929 | 0.910 |
| table_structure (11) | 0.490 | 0.500 | 0.672 | 0.510 | 0.869 | 0.869 |
| trend_explanation (14) | 0.681 | 0.544 | 0.699 | 0.680 | 0.733 | 0.748 |
| risk_factor (15) | 0.707 | 0.782 | 0.807 | 0.657 | 0.857 | 0.857 |
| business_description (14) | 0.689 | 0.784 | 0.820 | 0.772 | 0.902 | 0.902 |
| accounting_policy (10) | 0.725 | 0.660 | 0.750 | 0.635 | 0.668 | 0.668 |
| cross_section (9) | 0.696 | 0.646 | 0.746 | 0.619 | 0.756 | 0.756 |

---

## E1. Dense baseline

- **Hypothesis:** BGE-base embeddings with the filing filter are a reasonable first retriever.
- **Change:** `mode=dense`, top 10 from Qdrant (cosine, filtered by `doc_id` / filters).
- **Result:** Hit@5 0.808, Recall@10 0.824, MRR@10 0.683. Weakest slices: `table_structure`
  R@5 0.490, `cross_company` 0.564, `open_corpus` 0.583.
- **What happened:** prose ranks well, tables rank badly. Example: for "Apple's net sales in
  2025" the income statement was dense rank 63, while paragraphs that say "net sales increased"
  (without the number) filled the top 5. An embedding of a grid of numbers and `|` doesn't land
  near the question.
- **File:** `_baseline_minilm_l6` (mode `dense`).

## E2. BM25 (sparse) alone

- **Hypothesis:** keyword matching helps where dense fails: exact terms, numbers, tables.
- **Change:** `mode=sparse`, Qdrant sparse vectors with IDF; fastembed tokenizer and stemmer.
- **Result:** overall about the same as dense (Hit@5 0.838, R@10 0.802), 3x faster (7 ms).
  Better on `risk_factor` (0.782) and `business_description` (0.784); much worse on
  `trend_explanation` (0.544, paraphrased "why" questions) and `cross_company` (0.396).
- **What happened:** the two retrievers fail on different questions (the income statement:
  dense 63, BM25 4). Known tokenizer limits: "191,973" becomes two terms, "10-K" becomes "10" + "k".
- **File:** `_baseline_minilm_l6` (mode `sparse`).

## E3. Hybrid: dense + BM25 with RRF

- **Hypothesis:** since the failures differ, fusing both lists beats either one.
- **Change:** `mode=hybrid`: two prefetches (50 each, same filter), Qdrant RRF fusion.
- **Result:** best of E1-E3 on every overall metric: Hit@5 0.859, R@5 0.744 (+6.8 vs dense),
  R@10 0.868, MRR@10 0.762. `cross_year` R@10 0.983 vs about 0.85 for either alone.
  `table_structure` R@5 0.672 vs about 0.50.
- **What happened:** confirmed. Note Qdrant's RRF uses k=2 (`1/(2 + rank)`, 0-based), which
  strongly favours each branch's top results; k and per-branch weights are not tuned yet.
- **File:** `_baseline_minilm_l6` (mode `hybrid`).

## E4. Deterministic tie-break (reproducibility, not quality)

- **Hypothesis:** the same eval on the same index must give the same numbers.
- **Observed:** two runs of hybrid gave MRR@10 0.754 and 0.770 with no change. RRF gives equal
  scores to swapped ranks (dense #1 / BM25 #3 = dense #3 / BM25 #1); 38 of 89 flat queries had ties
  in their top 10, and Qdrant does not fix the order of ties.
- **Change:** sort fused results by RRF score, then dense cosine, then `chunk_id`; fetch 10 extra
  so ties at the cut-off are sorted first. Dense score, not `chunk_id` alone, because
  `chunk_id` order favours AAPL, 2021 and early sections, and that bias shifts with chunking.
- **Result:** two full runs identical (all modes, all metrics, every query's top 10). Hybrid
  MRR@10 settled at 0.762. Every saved result file includes this change.
- **Details:** "Decision: deterministic tie-break" in `backend/eval/README.md`.

## E5. Rerank with ms-marco-MiniLM-L-6-v2 (50 candidates)

- **Hypothesis:** a cross-encoder reads question and chunk together, so it should put the
  answer higher than hybrid.
- **Change:** `mode=hybrid_rerank`: hybrid top 50, cross-encoder scores breadcrumb + text, keep 10.
- **Result:** Hit@5 up (0.859 → 0.909) but everything else down: Hit@1 0.586, MRR@10 0.739,
  R@5 0.691. Tables collapse (R@5 0.672 → 0.510), `risk_factor` 0.807 → 0.657. Latency 7x.
- **What happened:** rejected. A small model trained on web passages pulls one answer chunk up
  and pushes other evidence and tables down. Possible extra cause: it reads at most 512 tokens.
- **File:** `_baseline_minilm_l6` (mode `hybrid_rerank`).

## E6. Rerank with ms-marco-MiniLM-L-12-v2 (50 candidates)

- **Hypothesis:** the deeper sibling (12 layers) fixes E5's losses.
- **Result:** no meaningful change vs E5 (MRR@10 0.753, R@5 0.710); tables even lower (0.424).
  Latency 377 ms p50.
- **What happened:** rejected. Model depth isn't the problem; the training domain / input
  length is.
- **File:** `_rerank_minilm_l12`.

## E7. Rerank with BAAI/bge-reranker-base (50 candidates)

- **Hypothesis:** a larger, more general reranker (278M) does better than MiniLM.
- **Result:** about equal to plain hybrid (MRR@10 0.773 vs 0.762, R@5 0.738 vs 0.744), best
  `cross_section` (0.844) and `accounting_policy` (0.775), still poor on tables (0.450).
  Latency 1.3 s p50 (about 40x hybrid).
- **What happened:** rejected: no net gain for the cost.
- **File:** `_rerank_bge_base`.

## E8. Rerank with cross-encoder/ettin-reranker-150m-v1 (50 candidates)

- **Hypothesis:** a newer ModernBERT-based reranker that reads long inputs (max 7,999 tokens,
  vs 512 for MiniLM / bge-base) handles long table chunks better.
- **Result:** large gain on everything: Hit@1 0.818 (+20 vs hybrid), Hit@5 0.980, MRR@10 0.917
  (+15.5), R@5 0.838 (+9.4), R@10 0.940, nDCG@10 0.867. Tables R@5 0.869 (vs 0.672),
  `exact_numeric` 0.929, `cross_year` 0.944. Only `accounting_policy` drops (0.750 → 0.668).
  Latency 1.8 s p50, 6.0 s p95 (1.2 s to score 50 pairs on GPU).
- **What happened:** accepted as the reranker. Truncation at 512 tokens is a likely reason the
  others fail on tables; not yet tested (see open questions).
- **File:** `_rerank_ettin_cand50`.

## E9. Candidate sweep for ettin (10 / 20 / 30 / 50)

- **Hypothesis:** most of the gain needs only a few candidates, since hybrid already has the
  answer in its top 10 for 95% of questions; latency grows with the candidate count.
- **Change:** `--candidate-limit` 10, 20, 30 (50 = E8). The limit is both the hybrid prefetch
  per branch and the number of candidates reranked.
- **Result:**
  - 10 candidates already gives most of the gain: MRR@10 0.885, Hit@1 0.788 (just reordering
    hybrid's top 10; R@10 can't change: 0.867).
  - Latency is about linear: roughly 34 ms per candidate (340 / 671 / 955 / 1,761 ms p50).
  - 30 vs 50: equal on every @5 metric (R@5 0.835 vs 0.838, Hit@5 0.970 vs 0.980); 50 only
    clearly wins R@10 (0.940 vs 0.919), for +84% latency.
  - Tables need depth: `table_structure` R@5 is 0.742 / 0.752 at 10 / 20 and 0.869 at 30, so
    table answers sit around hybrid ranks 21-30.
  - High p95 comes from grouped questions: one rerank per group (up to 5).
- **What happened:** chose **30 candidates**: nearly all of E8's quality, including the table
  gains, at about half the latency.
- **Files:** `_rerank_ettin_cand10`, `_rerank_ettin_cand20`, `_rerank_ettin_cand30`.

## F. Final configuration and verification run

- **Change:** defaults set to ettin + 30 candidates (`core/config.py`, `.env`, `.env.example`);
  candidate limit moved from a code constant to the `RETRIEVAL_CANDIDATE_LIMIT` setting.
- **Result:** the untagged default run reproduces E9-30 exactly (Hit@5 0.970, R@5 0.835,
  MRR@10 0.907). Plain hybrid now prefetches 30 instead of 50: R@10 0.868 → 0.865, everything
  else equal.
- **File:** `2026-12-18_1.2` (no tag): the step 1.2 record.

---

## Open questions and next experiments

| Idea | Why | How |
|---|---|---|
| Test the truncation hypothesis | Does ettin win on tables because it reads past 512 tokens? | cap ettin at 512 tokens and re-run (needs a reranker max-length setting) |
| RRF k and weights | Qdrant default k=2 is top-heavy; weights untested | `models.Rrf(k=60, weights=[...])`, compare hybrid and hybrid_rerank |
| Separate prefetch from rerank pool | Prefetch 50 + rerank 30 may keep hybrid's R@10 and ettin-30's speed | separate setting for prefetch depth |
| Table-aware embedding text | Dense ranks tables badly (income statement at 63) | add table title / row labels to `embed_text`, rebuild, compare |
| Generation k | 1.3 decides how many chunks the LLM sees; that picks the metric column | choose k=5 or 10, then re-check 30 vs 50 candidates |
| Clean re-run | All files are `git_dirty: true` | commit, re-run the default eval |
| Spot-check the labels | Golden labels are AI-made, no human pass | read 10 of ettin's wins and losses by hand |

## Template for a new experiment

```markdown
## E<n>. <short title>

- **Hypothesis:** what you expect and why.
- **Change:** the one thing that differs from the current best (setting, model, code).
- **Command:** `uv run python eval/scripts/record_retrieval_eval.py ... --tag <tag>`
- **Result:** headline metrics vs the current best (Hit@1, Hit@5, MRR@10, R@5, R@10, p50/p95)
  and the slices that moved.
- **What happened:** accepted / rejected / inconclusive, and why.
- **File:** `_<tag>`.
```
