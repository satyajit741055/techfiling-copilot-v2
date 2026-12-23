# Generation experiments (step 1.3, isolated mode)

The generator on frozen contexts, one change at a time. Each entry has the hypothesis, what changed,
the result and what we concluded. Add new experiments at the end with the template at the bottom.

Files: `jsonl/<date>_1.3_isolated[_<tag>].jsonl` (summary line + one line per case) and
`summary/<...>.summary.json`. `_rescored` = the same LLM answers re-scored with a later validator
(`--rescore`). How the eval works: `backend/eval/README.md`, `docs/notes/1.3_eval_strategy.md`.

## Fixed setup (all experiments below)

| | |
|---|---|
| Model | Ollama `qwen2.5-7b-instruct` (Q4_K_M), temperature 0, JSON mode |
| Contexts | `eval/golden/generation_contexts.jsonl` sha `e42ac4ac36fa82f5` (golden `5c1ea3f10a2b8dcc`), `context_k` 5 |
| Cases | 69 single_doc records x (`gold`, `gold_distractors`, `no_gold`) + 4 scoped negatives (`no_gold`) = 211 |

**Reading the numbers.** Headline n: numeric correctness 30, false refusal 69, hallucination 73.
One case moves them by 3.3, 1.4 and 1.4 points. Run-to-run noise was measured at ~0 (G2), so every
flipped case is caused by the change; but with this few cases, read the flipped cases, not only rates.

## Summary (all scored with the current validator)

| # | Config | Numeric (gd) | Halluc. (no_gold) | False ref. (gd) | False ref. (gold) | Cit. recall (gd) | Numeric ceiling (gold) | Verdict |
|---|---|---|---|---|---|---|---|---|
| G1 | prompt v1 | 0.733 | 0.644 | 0.072 | 0.029 | 0.762 | 0.900 | baseline |
| G2 | v1 again | 0.733 | 0.644 | 0.072 | 0.029 | 0.762 | 0.900 | noise ~0 |
| G3 | validator: skip "December 31" | | | | | | | bug fix (in all rows) |
| G4 | prompt v2 (exact-match rule) | 0.767 | **0.562** | 0.072 | 0.072 | 0.773 | 0.867 | **accepted, default** |
| G5 | prompt v3 (= v2 + locate-each-part rule) | 0.800 | 0.562 | 0.058 | 0.116 | 0.759 | 0.833 | rejected |
| G6 | validator fixes (+ auto-cite tried) | 0.767 | 0.562 | 0.072 | 0.072 | 0.773 | 0.867 | fixes kept, auto-cite rejected |

## G1. Prompt v1 baseline
- **Result:** see the table. 47/73 `no_gold` cases answered, mostly near-miss substitutions (q001
  Americas segment given as iPhone sales). trend_explanation `no_gold` 12/12 answered.
- **File:** `2026-12-21_1.3_isolated` (`_rescored`: identical, 0 outcomes changed).

## G2. Noise check: v1 twice
- **Hypothesis:** Ollama at temperature 0 is not perfectly repeatable; the number of flips between two
  identical runs is the noise floor for comparing prompts.
- **Result:** 210/211 identical LLM answers, the one difference is wording only; 0 outcome flips.
- **What happened:** noise ~0 on this setup. Flips between prompts are real effects of the prompt.
  Determinism is not robustness: another machine, model build or wording can still move results.
- **File:** `2026-12-22_1.3_isolated_v1_rerun`.

## G3. Validator: day of a date is not a value
- **Change:** a 1-2 digit number right after a month name ("December 31", "Sept. 24") is skipped.
- **Result (via `--rescore`, no LLM):** v1 0 outcomes changed; v2 q064 `gold` unverified -> answered.
- Same change set: the parser accepts `"answer": null` when status is `insufficient_context` (v2's
  4 `invalid_output` were refusals). Can't be replayed on saved runs (raw text not stored); v3 had 0.

## G4. Prompt v2: answer only an exact match
- **Hypothesis:** an explicit "same line item, entity and period, else refuse" rule cuts near-miss
  answers on `no_gold` without more false refusals.
- **Change:** one rule added to v1 (see `prompts.py`).
- **Result vs G1:** hallucination -6 cases (0.644 -> 0.562), numeric (gd) +1, false refusal (gd) 0,
  false refusal (gold) +3, ceiling -1. 8 fixed, 5 broken. Broken: q022 / q072 cite too few sources
  (numbers in uncited chunks -> unverified), q034 left out $95.00 per share, q069 a new hallucination.
- **What happened:** accepted and made the default (`PROMPT_VERSION`, `Settings.prompt_version`): 6 fewer
  hallucinations for 3 more `gold` false refusals; for financial QA a refusal costs less than a wrong
  figure. Target (< 0.45) not met.
- **File:** `2026-12-22_1.3_isolated_prompt_v2_rescored`.

## G5. Prompt v3: locate each part before answering
- **Hypothesis:** v2's remaining 41 answered `no_gold` cases are stitched from related text, read from
  the wrong table/row, or from the model's own knowledge (q053: "Musk" in no source). Making the model
  find the sentence or cell (table title, row, column) for each part should cut them.
- **Change:** one rule added to v2.
- **Result vs G4:** hallucination unchanged (2 fixed: q022, q048; 2 broken: q039, q041); numeric (gd)
  +1; false refusal (gold) +3 (q018, q059 unverified, q069 refused); ceiling -1. 4 fixed, 5 broken.
- **What happened:** rejected. More refusals on answerable cases, no fewer hallucinations. Prompt
  wording looks exhausted for this 7B model; the next levers are in code or the model.
- **File:** `2026-12-22_1.3_isolated_prompt_v3`.

## G6. Validator fixes from the pipeline failures (`--rescore`, no LLM)
- **Hypothesis:** some pipeline failures (q020, q009, q070) are validator or policy problems, not the model.
- **Change:** (a) numbers echoed from the question are not checked ("within the next 12 months");
  (b) a number written out in full matches a scaled table (568,589,000 = 568,589 "in thousands");
  (c) `calculation` is checked by code: plain arithmetic over operands in the cited sources is
  computed here and backs an answer number with the same result (the model's result is ignored);
  (d) tried: auto-cite an uncited context chunk that holds an ungrounded number.
- **Result (v2, rescored):** with (d): hallucination 0.562 -> 0.603 (+3: q006, q029, q063), false refusal
  (gd) 0.072 -> 0.058. With the answer absent the model takes near-miss figures from chunks it doesn't
  cite; the citation mismatch was catching them. Without (d): 0 headline change on v2/v3; v1 q015
  no_gold now answered (its old refusal came only from the question's "100 basis points").
- **What happened:** (d) rejected. (a)-(c) kept: correct and tested, but (c) needs the model to write
  calculations as arithmetic (today it writes words), so it has no effect on saved runs yet.
- **Not done (scope):** "cells" table format for the context is implemented (`build_context(...,
  table_format="cells")`) but not the default and not measured. Remaining failures are listed in
  `../pipeline_results/pipeline_experiments.md` (P1) as known limitations.
- **Files:** `_rescored_fixes` for v1, v2, v3.

## Open finding: label gaps inflate the hallucination rate
Some `no_gold` answers are correct, from an unlabelled chunk that also states the answer (q030: the
three MSFT segments are named in `MSFT_10-K_2021_c0217`). The hallucination rate is an upper bound
until the judge / manual read separates real hallucinations from label gaps.

## Template for a new experiment

```markdown
## G<n>. <short title>

- **Hypothesis:** what you expect and why.
- **Change:** the one thing that differs from the current best (prompt version, model, validator).
- **Command:** `uv run python eval/scripts/record_generation_eval.py ... --tag <tag>`
- **Result:** headline metrics vs the current best and the flipped cases (`--compare`).
- **What happened:** accepted / rejected / inconclusive, and why.
- **File:** `_<tag>`.
```
