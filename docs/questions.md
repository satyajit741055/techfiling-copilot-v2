# Questions

Open questions from my mentor, grouped by step. I write my answer under `Answer:`.
After review, a question moves to **Answered** with a one-line takeaway.
**Optional** = nice to know, does not block the step.

---

## Open

_Nothing open right now._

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
  All 15 files match the old repo after removing it, so the old golden labels still line up.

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
