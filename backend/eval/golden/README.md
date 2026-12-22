# Goldens

Reading notes on the golden datasets.

## What's here

| File | What | Records | Used by |
|---|---|---|---|
| `golden.jsonl` | The golden set over all 15 filings (named `golden_retriever.jsonl` until 1.3) | 105 | 1.2 retrieval eval; 1.3 isolated generation and full-pipeline evals |

Schema + loader: `eval/scripts/golden.py` (`GoldenRecord`, `load_goldens`).
Check it loads: `uv run python eval/scripts/golden.py` (from `backend/`).

## `expected_values` (added in 1.3)

The numbers a correct answer must contain, for code-scored numeric correctness. 76 values in 30 records.

```json
"expected_values": [{"label": "iPhone net sales", "value": "191,973", "scale": "million", "unit": "USD", "period": "FY2021"}]
```

- **Which records:** single-filing records whose question explicitly asks for amounts (all `exact_numeric`
  and `table_structure`, plus other categories that ask "how much"). "Why / what drove" questions get none,
  even when their expected answer quotes figures; narrative answers are scored by the judge.
- **Which values:** only what the question asks for. Supporting figures, dates, identifiers (`ASC 606`,
  `Office 365`) and amounts written as words are left out.
- **Form:** `value` is the digits as printed (absolute; a loss of `(1,362)` is `"1,362"`, the label says
  "loss"); `scale` is the source's word or its table units; `unit` is one of `USD`, `USD per share`, `RMB`,
  `%`, `shares`, `count`. Matching uses the precision of the less precise side, so `$18.8 billion` and
  `$18,761 million` are the same value, while a `thousand`/`million` slip is not.
- **How it was labelled:** one record at a time with `eval/scripts/expected_values.py`: `show <id>` prints
  the record's grade-3/2 elements from `data/parsed/` (tables as rows x columns with units); values were
  copied from that output; `set <id> '<json>'` writes the line only if every value is found in a cited
  element and in `expected_answer`, and prints the row/column or sentence it was found in.
- **Checked by** `check_golden_labels.py` (every value located in a grade-3/2 element and in the
  expected answer; currently 76/76).
- **Judgement calls to review:** q009 (shares and dollars both required), q054 (revenue and cost effects,
  not the $79 million net), q059 / q070 (start and end balances, not every roll-forward line); skipped:
  q055 (RMB obligations only in a grade-2 element of a narrative question), q013 (lease term in years).

## How it was built

- Labelled by an LLM agent following a strict prompt. **No second human labelling pass.**
  The safeguards were rules + tools, not a human: every order, number and quote had to be copied
  from tool output over `data/parsed/`, one record at a time, each followed by a validator run.
- **Only `*.elements.jsonl` counted as evidence.** XBRL facts could help *find* a number, never be cited.
- Built in two rounds: q001-q075 (single filing), then q076-q105 (multi-filing + negatives).
- Final check: the validator (raw HTML + loader) reported 0 errors and 26 warnings, all reviewed by hand
  as false positives (near-duplicate paragraphs about a different metric, coincidental number matches,
  prior-year comparatives, negative terms in unrelated text). Then every cited element of every record
  was re-opened and re-verified.

## How a record is scored (why the fields exist)

```
chunk (doc_id, element_orders=[...])   matches   item (doc_id, value=[...])
          when same doc_id AND they share at least one order
```

- A **chunk is relevant to an item** if it's from the item's `doc_id` and contains at least one of
  the item's orders. Labels live at the **element** level, so re-chunking never invalidates them.
- **Each item is credited at most once.** Finding any one copy of a fact is enough.
  Recall = items found / items listed. nDCG uses the relevance grades.
- **Grouped records** are scored per group, then averaged. A grouped query is a hit only if
  **every** group gets a hit.
- **Negative records are counted but not scored** by retrieval metrics (nothing to find). They matter
  for generation (refusal) and the Phase 2 router.

Consequences that drove the labelling rules:
- Miss a copy of a fact -> a retriever that finds that copy is scored as a miss (false negative).
- Label evidence outside the record's scope -> it can never be retrieved -> recall is capped below 1.
- A group without grade-3 evidence -> the query can never count as a hit.

## Anatomy of a record

```json
{
  "id": "q001",
  "query": "What were Apple's iPhone net sales in fiscal 2021?",   // analyst wording, names company + year
  "scope_type": "single_doc",          // where the retriever may search (table below)
  "doc_id": "AAPL_10-K_2021",          // set only for single_doc and doc-scoped negatives
  "category": "exact_numeric",         // content type, for per-category metrics
  "difficulty": "easy",
  "expected_answer": "$191,973 million.",   // written only from the cited elements
  "relevant": [{                       // one item = one fact in ONE filing
    "match_by": "element_orders",
    "value": [259, 411],               // EVERY element in that filing stating the fact (all copies)
    "relevance": 3,                    // 3 answers it, 2 supports, 1 background
    "doc_id": "AAPL_10-K_2021",        // required on every item
    "evidence": "Net sales by category > iPhone (1) | 191,973",   // verbatim quote, >= 4 words
    "reason": "Table AAPL_10-K_2021_t015 (Item 7) ... same value in t029 (Item 8, Note 2)"
  }],
  "notes": "Later filings repeat 191,973 as a comparative; not in scope."
}
```

Optional fields: `filters`, `group_by`, `groups`, `group_limit` (multi-filing scope),
`negative_search_terms` (negatives only), `notes`.

## Scope types

| scope_type | Retriever searches | How it's scoped | Count |
|---|---|---|---|
| `single_doc` | one filing (the app's normal mode: user picked a filing) | `doc_id` | 69 |
| `open_corpus` | all 15 filings; must find the right company **and** year itself | nothing | 6 |
| `cross_year` | one company, >= 2 years | `filters` / `group_by fiscal_year` | 12 |
| `cross_company` | >= 2 companies, one year | `filters` / `group_by ticker` or `doc_id` | 9 |
| `cross_company_year` | >= 2 companies and >= 2 years | grouped + year range, or discovery | 3 |
| `negative` | one filing or all; the answer is in **none** | `doc_id` or nothing | 6 |

Multi-filing **mechanisms** (how the scope is expressed; maps to Qdrant filters later):

| Mechanism | Example | Retrieval |
|---|---|---|
| grouped | `filters {"ticker": "AAPL"}`, `group_by "fiscal_year"`, `groups [2021, 2025]` | one search per group |
| range | `filters {"ticker": "MSFT", "fiscal_year": {"gte": 2023, "lte": 2025}}` | one flat search |
| list | `filters {"ticker": "TSLA", "fiscal_year": [2021, 2025]}` | one flat search, any of |
| discovery | `group_by "ticker"`, no `groups`, `group_limit 3` | retriever picks the top groups itself |

Rules: `fiscal_year` is an integer; the `group_by` field never also appears in `filters`; every
in-scope filing needs its own grade-3 item; nothing may come from outside the scope.

## Key labelling rules

- **Copies:** 10-Ks repeat facts (MD&A table, financial statement, note, segment note; Critical
  Accounting Estimates duplicating Note 1; a paragraph split at a page break). All copies of one fact in
  one filing go into **one** item's `value`. Different facts -> separate items.
- **Grades:** at least one grade 3 per record; headings are never grade 3.
- **Category rules:** `risk_factor` grade 3 must be in Item 1A; `cross_section` needs >= 2 sections of
  one filing; `table_structure` grade 3 is the table; `accounting_policy` grade 3 is the policy text,
  not a paragraph that only mentions the topic.
- **Negatives:** `expected_answer` = `Not disclosed in these filings`; >= 4 searched terms (8-9 in
  practice); absent from **all five** filings of that company (no "disclosed in 2022 but not 2023" tricks).
- **open_corpus uniqueness:** the answer must appear in no other filing, so comparative columns rule out
  most financial-statement numbers. Good candidates: point-in-time facts (headcount, holders of record),
  year-specific narrative, FY2025 figures.

## Comparative years (important for this project)

Every 10-K repeats ~3 years of income-statement figures and 2 balance-sheet year-ends. The goldens
handle this by **design**, so the metric stays fair:
- A fact about year Y is labelled from **the FY-Y filing's own current-year column** only.
- Grouped queries: a comparative in another filing would sit in the wrong group, so it isn't labelled.
- Range/list queries pick facts that **no single filing covers alone** (point-in-time facts, or years
  further apart than the comparatives, e.g. `[2021, 2025]`).
- Effect: a retriever that returns a comparative copy from a different filing gets no credit. That's
  rare by construction, but it is a known blind spot.
- **Gap vs our domain decision** ("comparative-year figures are valid answers"): no record asks about
  a prior year from a later filing (e.g. FY2024 filing, FY2022 question). That case is untested. See Q27.

## Composition

- 75 single-filing records (single_doc + open_corpus), **exactly 5 per filing**.
- Categories (all 105): exact_numeric 26, risk_factor 15, trend_explanation 14, business_description 14,
  table_structure 11, accounting_policy 10, cross_section 9, negative 6.
- Difficulty: easy 30 / medium 45 / hard 30. 309 relevant items in total.
- Grade-3 evidence: 33 records with a table, 79 with a paragraph.

## Known caveats

- **AI-labelled, no human pass.** Spot-check a sample yourself before trusting small metric differences.
- **Labels are tied to parser output** (`element_orders`). `eval/scripts/check_golden_labels.py` checks
  every item against `data/parsed/` (orders exist, `evidence` is inside one of the item's elements) and
  records a hash of each elements file. Re-run it after any parser change. Current: 309/309 items OK
  (q044's evidence was updated to the row path after the hanging-indent fix; same element).
- **Retrieval-only goldens.** Generation goldens come in 1.3.
- **Small sample.** 75 single-filing queries: one query is ~1.3 points, so small metric gaps are noise.
- Not checked by the schema model (needs data): orders exist, evidence is inside the element, every
  answer number sits in the right year column, uniqueness for open_corpus.
