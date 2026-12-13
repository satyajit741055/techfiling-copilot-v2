# Questions

Open questions from my mentor, grouped by step. I write my answer under `Answer:`.
After review, a question moves to **Answered** with a one-line takeaway.
**Optional** = nice to know, does not block the step.

---

## Open

### Step 0.3 - Wrap-up quiz (answer in 1-3 lines each)

#### Q19. Catching hierarchy bugs automatically
The hanging-indent bug passed every automatic check. Propose one automatic check that would have caught
it, and say what that check would get wrong.

Answer:

#### Q20. Element order as a golden label
Golden labels point at `element_orders` (position in `elements.jsonl`). Give one parser change that
would silently break them, and a more robust way to anchor a label to its evidence.

Answer:

#### Q21. period_end vs report_date
`check_coverage` now checks the parsed `period_end` (from the filing's `dei:` tags) against the manifest's
`report_date` (from the SEC API). What kind of bug does this catch, and why does it matter for this project?

Answer:

#### Q22 (interview). "How did you make sure your document parser didn't lose or corrupt data?"
Answer like you would in an interview: 4-5 sentences. Mention at least one limit of your checks.

Answer:

### Step 1.1 - Chunk + index

#### Q25. The Chunk model
Sketch the Pydantic model for one chunk (fields + types). Which fields go into the Qdrant payload, and which
need a payload index for filtering?
Hint: design for each consumer. Retrieval filters (which filters will the API/agent use?); retrieval eval
(golden labels point at `element_orders`: how do you know a chunk contains a labelled element?); citations
(what does the answer show, what lets the validator check a quote?); re-indexing (what makes `chunk_id` the
same on every run, so points are updated, not duplicated?); 1.1 eval (token-size distribution).
Docs: https://qdrant.tech/documentation/concepts/indexing/#payload-index

Answer:

#### Q28. Chunking rules and token budget
Write the rules as a short list: (a) when a chunk ends (section change? heading? budget?), (b) what happens
to headings (own chunk, or context for the text after them?), (c) a paragraph longer than the budget,
(d) tiny chunks, (e) overlap: yes or no, and why. Then give the token budgets for text and for tables, and
justify them with BGE's 512-token limit and the reranker (query + chunk must fit together).
Data (chars, all 15 filings): paragraph p50 307 / p95 1,210 / max 3,647; table markdown p50 544 /
p95 2,618 / max 6,685; 2,810 headings (p50 26 chars).

Answer:

#### Q30. Who owns the shared model instance?
"Create once, share everywhere": should the factory cache what it returns (e.g. `lru_cache`), or should the
caller (a script's `main()`, later the FastAPI lifespan) create it once and pass it on? Pick one and say
what it means for tests and for the memory used by the model.

Answer:

#### Q31. Which factory parameters does a real caller need?
`create_embedder` accepts `model_name`, `mode`, `device`, `cache_dir` and `settings`. Each override is a
second source of truth next to `.env`. Name the caller (indexing script, eval, API, test) that needs each
one, and drop the ones nobody needs.

Answer:

#### Q34. Integer or keyword index for `fiscal_year`?
The payload indexes use `keyword` for `ticker`, `section` and `doc_id`, but `integer` for `fiscal_year`.
Which kind of filter does a keyword index not support, and which question in this project needs it?
Docs: https://qdrant.tech/documentation/concepts/indexing/#payload-index

Answer:

---

## Answered

### Step 0.1 – Repo setup

- **`pyproject.toml` vs `uv.lock`:** pyproject = intent (direct deps, version ranges);
  uv.lock = reality (full resolved tree incl. transitive deps, exact versions + hashes).
  Commit both, so laptop, CI and Docker install the same bytes.
- **Settings class vs `os.getenv`:** fail fast at startup with validation, real types
  (`int`, `Path`, `SecretStr`), secrets hidden in logs, easy to override in tests. Keeping it
  all in one place is the smallest benefit.
- **Compose without a volume:** data lives in the container layer and is lost on `down`. Declare a volume.
- **Where files live:** `pyproject.toml` in `backend/` (self-contained Python project, later the
  Docker build context); `docker-compose.yml` at the root (runs all services, owned by none).
- **App config vs infra config:** Settings = what the Python code needs (SEC user agent, Qdrant URL,
  collection). Compose = infrastructure (volumes, ports). A volume name never goes in Settings.
- **Q1 Package layout:** `src/techfiling/`. `techfiling` is the name of the whole product package;
  the layers (`core`, `ingestion`, `retrieval`, …) are subpackages inside it, e.g.
  `techfiling.core.config`, the same way FastAPI has `fastapi.routing`. Src layout forces an install,
  so tests import the code exactly as production does.
- **`uv init` vs `uv init --package`:** plain `uv init` (= `--app`) has no `[build-system]`, so the
  project itself is never installed and `import techfiling` fails. `--package` adds a build backend
  and the src layout.
- **Q4 Named volume vs bind mount:** named volume. On Docker Desktop for Windows a bind mount from
  `C:\` crosses the Windows ↔ Linux VM boundary: slow file I/O, and file locking/fsync can misbehave,
  which is bad for a database. A named volume lives inside the VM's Linux filesystem: fast and safe.
  Cost: you can't browse the files from Explorer.
- **Q5 `down -v`:** it **deletes** the named volumes → your Qdrant index is gone. Use it on purpose
  for a clean re-index, never by habit.
- **Q2 Settings fields:** test for "required": *can I write one value that works for everyone in
  local dev?* Yes → default. Only `sec_user_agent` is required (it identifies you, format
  `"Name email"`, and lives in `.env`, never in a committed file). Defaults:
  `sec_max_requests_per_second = 5` (SEC allows 10; keep a margin), `qdrant_url = "http://localhost:6333"`
  (full URL: scheme + host + port), `qdrant_collection = "techfiling"`,
  `data_dir` = `<repo root>/data`, computed from `Path(__file__)` instead of a relative path,
  so it does not depend on the folder you run from. Docker overrides it with `DATA_DIR=/data`.
- **Q3 Config test isolation:** Settings reads, in order: `Settings(...)` arguments → env vars →
  `.env` → field defaults. A "missing value raises" test that ignores this **fails on my laptop**
  (my `.env` sets the value) and **passes in CI** (no `.env`), so the result depends on the machine.
  Switch off both outside sources: `monkeypatch.delenv("SEC_USER_AGENT", raising=False)` for the env
  var (pytest restores it after the test) and `Settings(_env_file=None)` for the file.
  Test: *Given no `SEC_USER_AGENT` in env and `.env` disabled, when I create `Settings(_env_file=None)`,
  then `pydantic.ValidationError` is raised.* Add a happy-path test too: set the var with
  `monkeypatch.setenv` and check the defaults (`qdrant_url`, `data_dir`).

#### Q6. Why is `get_settings()` a cached function instead of `settings = Settings()` at module level?

Answer: Both build Settings only once, so "load once" is not the difference. The cached function is
**lazy**: nothing is read or validated at import time, so importing a module (tests, tools, `--help`)
does not crash when `SEC_USER_AGENT` is missing. It is also **overridable**: tests call
`get_settings.cache_clear()` or pass their own `Settings(...)`, and FastAPI can inject it with
`Depends(get_settings)` and swap it via `dependency_overrides`. It has nothing to do with memory leaks.

#### Q7. You clone the repo on a new laptop. List the commands to get to green tests and a running Qdrant.

Answer:
1. `git clone …` then `cd techfiling-copilot-v2`
2. `Copy-Item .env.example .env` and fill in `SEC_USER_AGENT`
3. `cd backend` then `uv sync`
4. `uv run pytest -v` (and `uv run ruff check .`)
5. `cd ..` then `podman machine start` (`podman machine init` the first time)
6. `podman compose up -d qdrant`
7. `curl.exe http://localhost:6333/readyz`

Steps people forget: `uv sync`, the `.env` file, starting the VM, naming the service.
`uv run pytest ruff` is not valid (pytest would treat `ruff` as a test path).

#### Q8 (interview). "How do you manage configuration and secrets in your Python services?"

Answer: "I keep config out of code, in environment variables (12-factor). One typed pydantic-settings
class reads them and validates at startup, so a missing or wrong value fails fast instead of crashing
mid-request. Secrets are `SecretStr`, so they never show up in logs or reprs. Locally they come from a
gitignored `.env` with a committed `.env.example`. In production the platform injects them from a secret
manager (e.g. AWS Secrets Manager into ECS task env vars), never baked into the image or the repo, and I
can rotate them without a code change."

### Step 0.2 – Download

- **Q9 Fiscal year:** use `reportDate` (period end), not `filingDate`. Counterexample: TSLA FY2024 ends
  2024-12-31 but is filed 2025-01-29, so `filingDate` would label it FY2025. AAPL (Sep) and MSFT (Jun)
  happen to file in the same calendar year, which hides the bug. Caveat: 52/53-week years ending in early
  January would break the `reportDate[:4]` rule too (not an issue for these 3 companies).
- **Q10 Running twice:** make it **idempotent**: skip files already on disk, record `skipped` in the
  manifest, and add a `--force` flag to re-download. Re-downloading every time wastes SEC requests, and if
  the HTML ever changes, the golden labels (parser `element_orders`) silently break. Store a sha256 per
  file to detect that. Write to a temp file and rename, so a crash never leaves a half file that
  "skip if exists" would trust.
- **Q11 10-K/A:** exclude, match `form == "10-K"` exactly. Amendments are often partial (e.g. only
  Part III) and would give a second file for the same (ticker, FY), overwriting or duplicating the original.
- **Why `find_10k_filings` reads older pages:** the submissions JSON only has the ~1000 most recent filings
  in `filings.recent`; older ones are split into extra files listed in `filings.files`. Big companies file a
  lot (insider-trade Form 4s etc.), so 1000 filings can be only a few years. Real numbers (Dec 2026): MSFT's
  `recent` goes back only to 2020-10-19, so FY2021 is just inside and **FY2020 would need an older page**.
  The loop reads `recent`, stops as soon as every wanted year is found, and only then fetches older pages:
  correct for any year range, no wasted requests.
- **Why `write_atomic` (write `.part`, then rename):** writing a 1.5 MB file is not instant. If the process
  dies mid-write (Ctrl+C, crash), a truncated file stays on disk under the final name. The next run sees
  "file exists", skips it, and 0.3 parses half a 10-K (Item 8 silently missing). Rename (`Path.replace`) is
  atomic on the same disk: the final name either points to a complete file or does not exist. Same pattern
  editors, pip and databases use.
- **SEC CDN script:** every response ends with a bot-protection `<script src="/random-path">`, so raw bytes
  differ on every download. `content_sha256` hashes the content with that tag removed; the raw file is kept as-is.
  With that tag removed, the content hash is stable across downloads, so golden labels keep lining up.

### Step 0.3 – Parse

#### Q12. Old golden labels vs a new parser

Answer: (a) Port the old parser closely. The logic took a week of edge-case work, and identical element
order keeps the old golden labels (`element_orders`) valid without remapping. Cost: I own ~1,440 lines I
didn't type, so I must be able to explain them. Verify it, don't assume it: diff the new `elements.jsonl`
against the old ones (this is the 0.3 eval).

#### Q13. What does one parsed element look like?

Answer: Per filing the parser writes three files:
- `<doc_id>.document.json`: filing metadata (`Document` without `elements`: company, ticker, CIK, FY, period end).
- `<doc_id>.elements.jsonl`: one `Element` per line, in reading order: `doc_id`, `order`, `type`
  (heading | paragraph | table), `part`, `section`, `section_title`, `text`, `table` (nested
  `Table` -> `Column`s, `Row`s -> `Cell`s, plus `markdown`).
- `<doc_id>.facts.jsonl`: every iXBRL `ix:nonFraction` fact joined with its context (period, dims).
  Facts are keyed by fact id, **not** by element order. The link is `Cell.fact_ids` inside table elements.

Why each field matters downstream: `order` = citation anchor and golden label target; `part`/`section`
= metadata filter + section-aware chunking + "Item 7" in citations; `type` = never split a table
mid-row; `table.markdown` = what gets embedded and shown to the LLM.

#### Q14. Explain-back: finding the real section start

Answer: Three separate guards:
1. **TOC table** -> `classify()` marks a table `toc` if >=50% of cells are `#anchor` links, **or** >=5 rows
   (and >=60% of rows) start with "Part …"/"Item …". `toc` (and `layout`) tables are dropped. Two signals,
   because some TOCs have no links.
2. **Cross-reference sentences** ("see Item 7…") -> `detect_section()` rejects long lines (>150 chars;
   >90 if not bold). A non-bold line only counts if its title is capitalised and doesn't end in `.`, `,`, `;`.
3. **Order must move forward** -> a non-bold heading match is accepted only if its `section_order` is
   **after** the current Item/Part. A stray "Item 7" seen while already in Item 8 is ignored.
Bold short lines are trusted directly (`is_bold`). Headings laid out as small tables ("Item 1. | Business")
are retried with/without a cell separator.

#### Q15. Explain-back: a messy financial row

Answer: `raw_rows()` first expands `colspan`/`rowspan` into a grid, so every cell has `start` + `span`.
`merge_fragments()` drops empty cells and glues fragments by type: `$` (CURRENCY) + `191,973` (NUMBER) ->
`$191,973`; `$` + `(1,234` (NUMBER, negative) -> `$(1,234`; then `)` (SUFFIX) glues onto the value ->
`$(1,234)`. The merged span covers all fragments. `column_groups()` builds the logical columns from the
spans of value cells in the **data rows** (numbers, dashes, fact cells, plus the label column), merging
overlapping intervals. Header rows are then **projected** onto those columns (headers don't define them).
End result: label + 2 cells: `Cell(text="$191,973", value=191973.0, currency="$")` and
`Cell(text="$(1,234)", value=-1234.0)`. Markdown renders `| … | 191,973 | -1,234 |` (currency kept in
`Cell.currency`, not in the markdown).

#### Q16. Explain-back: why compare against XBRL facts?

Answer: An iXBRL 10-K tags its numbers with `ix:nonFraction` (value, `scale`, `sign`, period context,
concept). That is the filer's own machine-readable truth, inside the same file. `validate()` checks
per table: **value_match** (parsed number == fact), **sign_match** (my parentheses parsing vs `sign="-"`),
**period_purity** (each column maps to one period, so columns are aligned), **concept_purity** (each row
maps to one concept, so rows are aligned), **header_period_agreement** (column header year == fact period).
Why it's good: free automatic labels for every tagged table in all 15 filings, so table quality is a
**number**, not a feeling. What it can't catch: untagged tables (many MD&A / non-GAAP tables), row
labels and hierarchy (`path`), dropped tables or rows, section assignment, paragraph text. Those still
need spot checks by eye.

### Step 0.3 - Parse (coverage check)

#### Q17. A total that "does not add up"

Answer: **False alarm from the checker; the parser's numbers are right.** `t026` is the Statement of
Shareholders' Equity, a **roll-forward**, not a list of items with a total: each component goes
Beginning balance + movements = Ending balance. The grand total is the sum of the three component
*ending balances* only: 83,276 + (-19,154) + (-7,172) = **56,950** = "Total shareholders' equity, ending
balances". `check_totals` adds *every* row above in the group (beginnings, movements, endings), so it
can never match on this table type. Same for MSFT "Total stockholders' equity" and the fair-value
roll-forwards. Lesson: a rule-based checker encodes an assumption ("total = sum of rows above"), and
some table types break it. Read a flagged item before trusting the flag.

**Bonus, a real parser bug that the checker did NOT flag:** the paths say `Common stock and APIC >
Retained earnings > ...` and `Common stock and APIC > AOCI > ...`. Wrong: the three components are
siblings. Cause: Apple uses a **hanging indent**. `Common stock…:` has `padding-left: 1pt`;
`Retained earnings…:` has `padding-left: 10pt; text-indent: -9pt`, so it is *drawn* at 10 - 9 = 1pt,
same as its sibling. `padding_left_pt()` ignores `text-indent`, sees 10pt > 1pt, and nests it.
Values, columns and facts are all correct, so `validate()` and `check_coverage` both pass (see Q16:
neither checks row hierarchy). It still matters for RAG: the path is the row label in the markdown the
LLM reads.

#### Q18. "Excluded by design"

Answer: The 2.5% gap is text that is removed on purpose: (1) **page furniture**, i.e. running headers
and footers in `position:absolute` blocks ("Apple Inc. | 2021 Form 10-K | 23"); (2) **table of
contents** tables; (3) **repeated short lines and page numbers** (5+ repeats, <= 80 chars, e.g. MSFT's
"PART II Item 7" header on every page, which is why `item`/`part`/page numbers top its missing words).
Why drop it: it carries no facts, and inside a chunk it adds noise to the embedding. Worse, a TOC line
like "Item 7. Management's Discussion… 21" looks highly relevant to many queries but contains nothing.
**Risk:** the checker removes the same categories from the HTML *before* measuring, so anything a too-
broad rule drops is invisible to the score: words stays at 100% while real content is gone (e.g. a
real short line repeated 5+ times). That's why the report also shows `coverage_all_visible` and the
excluded counts, and why the parser keeps "(In millions)" lines and bold Item headings even when they
repeat. A 100% score means "100% of what we decided counts", so the exclusion rules need their own spot checks.

### Step 1.1 - Chunk + index

#### Q23. Characters or tokens?

Answer: **Tokens**: embedding models read tokens, and BGE truncates at 512 tokens **silently**
(sentence-transformers drops the tail, no error). Keep the chunker model-agnostic and guard at the
embedding stage: read the model's real limit (`min(max_seq_length, tokenizer max)`) and **fail loudly**
on overflow (e.g. at 94% of the limit). Why characters are a weak proxy here:
prose is ~4 chars/token, but table markdown (digits, `|`, `,`) packs many more tokens per character,
which is why tables need a lower limit (e.g. 900 vs 1200). Also plan for the **reranker** (1.2): a
cross-encoder reads query + chunk together within ~512 tokens, so chunks must leave room for the query.
Production choice: size in tokens with the embedding model's tokenizer (name from config, so it stays
swappable) **plus** the guard.

#### Q24. Big tables

Answer: Keep a table whole if it fits. Otherwise split **by rows**, never mid-row, and repeat in every
piece: (1) **column headers** (periods), (2) **title + units** ("Balance sheets (In millions)"; without
units, 152,987 is ambiguous, a classic hallucinated-number cause), (3) the **row path** already in the
label (`Current assets > Total current assets`), (4) **filing context in the text** ("AAPL 10-K FY2024,
Item 8"), because the embedding sees only the text, not the payload. Prefer splitting between groups
(heading + its rows + total), not inside one.

#### Q29. Where does BM25 live?

Answer: **Qdrant sparse vectors, with `fastembed`'s `Qdrant/bm25`.** Qdrant over a separate library: one
system, so the same `ticker`/`fiscal_year` filter applies to dense and sparse in one query; the sparse index
is stored and shipped with the collection; fusion runs server-side (`prefetch` + RRF). `fastembed` over a
hand-written BM25: English stemming (revenue = revenues) and stopword removal, maintained by Qdrant to
match its `modifier: idf`. The client computes term weights; Qdrant applies IDF from collection stats.
Verify on real text before trusting it: numbers ("191,973" likely splits into two tokens), "U.S." may
become the stopword "us", tickers and "10-K". Open: which text BM25 sees (`text` or `embed_text` with the
breadcrumb), and whether Qdrant's RRF supports weights in your version (else fuse in Python).

#### Q32. Qdrant point IDs

Answer: **`uuid5(PROJECT_NAMESPACE, chunk_id)`**, a name-based UUID: a SHA-1 hash of a fixed namespace UUID
plus the `chunk_id`. The same chunk gets the same ID on every run and every machine, so (1) re-indexing
updates points instead of duplicating them (idempotent upsert), and (2) any code can fetch a point straight
from its `chunk_id` (neighbour chunks, citation checks) without a lookup table. A random `uuid4` gives new
IDs each run: upserts add duplicates and `chunk_id` lookups stop working. Keep `chunk_id` in the payload,
because the hash is one-way. Not Python's `hash()`: it is randomised per process for strings
(`PYTHONHASHSEED`). Not a row number: it changes when the chunk order changes.

#### Q33. When the collection already exists

Answer: **One immutable collection per (chunk run, embedding model): stop with an error if it exists, and
delete + rebuild only with an explicit `--recreate` flag.** Name it `techfiling_<chunk_run>_<model_dir_name>`;
`techfiling_<chunk_run>` alone would let two models overwrite or mix incompatible vectors. Effect on chunks
deleted since the last run: **recreate** removes them (clean, but the old index is gone and search is down
while it rebuilds); **upsert** keeps them as orphans, so search can return chunks that no longer exist;
**fail** touches nothing (safe default). Chunk runs are timestamped and never edited, so a new chunking
always means a new collection and in-place upsert is never needed. Serving: the API reads the collection
name from config. Production pattern: a Qdrant **alias** (`techfiling` -> current build); build and verify
the new collection, switch the alias atomically, and roll back by switching it back. Cost: old collections
pile up, so delete old builds (keep the last N).

### Step 0.4 - Golden set

#### Q26. Explain the old golden record, then design the model

Answer: `scope_type` tells the retriever **where it may search** (and picks the scoring): `single_doc`
= the app's normal mode, search only `doc_id`; `open_corpus` = all 15 filings, it must find company + year
itself; multi-filing types are scoped by `filters` (single value / list / `{gte, lte}` range) and/or
`group_by` + `groups` (one search per group; a grouped query is a hit only if **every** group gets a hit).
`relevant[]`: one item = **one fact in one filing**; `value` = every element in that filing stating it
(all copies), credited at most once; `relevance` 3/2/1 feeds nDCG; `evidence` is a verbatim quote that
lets a checker prove the label still points at the right element. Negatives have `relevant: []`, so
retrieval **counts but doesn't score** them; they test refusal (1.3) and routing (Phase 2). Model:
`Literal` for scope_type/category/difficulty/group_by/relevance, strict ints for years, `extra="forbid"`,
plus cross-field rules (scope vs evidence, groups covered by grade 3). See `backend/eval/scripts/golden.py`.

#### Q27. Comparative-year labels

Answer: Retrieval does search multi-year data, but labels say **which** copy gets credit. It matters for
scopes that span filings: `open_corpus`, `cross_year`, `cross_company_year`. The golden set avoids the conflict by
design: year Y is labelled only from the FY-Y filing's own column; open_corpus answers must be unique to
one filing; range/list questions use facts no single filing covers. Grouped queries are safe anyway
(another filing's comparative lands in the wrong group). Remaining gaps: (1) a comparative copy from
another filing gets no retrieval credit (rare by construction); (2) **no record tests the domain decision
itself** ("FY2024 filing, ask about FY2022"), so add a few `single_doc` comparative-year records, and the
1.3 validator must accept such answers.
