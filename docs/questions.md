# Questions

Open questions from my mentor, grouped by step. I write my answer under `Answer:`.
After review, a question moves to **Answered** with a one-line takeaway.
**Optional** = nice to know, does not block the step.

---

## Open

### Step 0.1 – Wrap-up quiz (answer in 1–2 lines each)

#### Q6. Why is `get_settings()` a cached function instead of `settings = Settings()` at module level?

Answer:

#### Q7. You clone the repo on a new laptop. List the commands to get to green tests and a running Qdrant.

Answer:

#### Q8 (interview). "How do you manage configuration and secrets in your Python services?"
Answer like you would in an interview: 3–4 sentences.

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
