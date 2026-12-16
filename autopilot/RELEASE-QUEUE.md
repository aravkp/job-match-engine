# Release queue

Finished work that a person has to switch on. Nothing here is applied automatically. Each step gives what it is, the
exact command or click-path, the risk and the rollback. Sessions add steps at the end, saying where each belongs in
the order. T31 tidies everything into one ordered list.

## Facts every step relies on

- All code for this project lives in this repo: app, worker, migrations, Dockerfile, Caddyfile, CI workflows, backup
  and deploy scripts. There is no other place to change them.
- Before changing anything that is deployed (the server's `.env`, Caddy, compose, cron, backups), read what is running
  there first and compare it with this repo.
- The repo is public. Keys, `.env`, the eval corpus, backups and posting text never go into it.
- Runs had no Gemini key and no real database. Everything LLM-side was tested only against the fake model.

---

## Phase 0 (T02): Database migrations, Docker clean-clone check, and GitHub CI

Order: run step 1 locally after reviewing Phase 0, and check step 2 after the branch is pushed to GitHub.

### 1. Clean-clone local Docker database check (Phase 0 exit check)
- **What:** Verify `docker compose up -d db && make migrate test` against the `pgvector/pgvector:1.0.0-pg17` container (Docker is not available in the unattended build environment).
- **Exact command:**
  ```sh
  # From a clean clone with .env containing POSTGRES_PASSWORD and DATABASE_URL:
  docker compose up -d db && make migrate test
  ```
- **Risk:** Low. Runs only locally against Docker's Postgres volume; catches any Postgres 17 / pgvector 1.0 differences from local Postgres 18.3 / pgvector 0.8.1.
- **Rollback:** `docker compose down -v` removes the local container and volume.

### 2. Confirm the first CI run on GitHub is green (and check Action major versions)
- **What:** Confirm the first CI run on GitHub is green for `.github/workflows/ci.yml` (`uv sync --locked`, `make migrate`, `make check` against `pgvector/pgvector:1.0.0-pg17`), and confirm `actions/checkout@v4` and `astral-sh/setup-uv@v5` are the desired pinned major versions (Context7 was unavailable in the unattended run to check latest Action majors).
- **Exact click-path:** Open the repository on GitHub -> **Actions** tab -> **CI** workflow -> inspect the latest run for `autopilot/build` (or PR) and confirm all steps pass green.
- **Risk:** Low. If an Action major tag is deprecated or fails on `ubuntu-latest`, CI fails safely before any merge.
- **Rollback:** Update the `uses:` major tag in `.github/workflows/ci.yml` or revert the commit on `autopilot/build`.

---

## Phase 0 (T03): AI Studio limits and Phase 0 probe scripts

Order: complete steps 1-4 locally with your own `GEMINI_API_KEY` and one public board token per ATS before merging Phase 0 into `main`.

### 1. Record real AI Studio rate limits and read date in `config/limits.yaml`
- **What:** Replace the unconfirmed placeholder limits (`rpm`, `rpd`, `input_tpm`) under `llm.models.gemini-3.5-flash-lite` in `config/limits.yaml` with the real values shown in your Google AI Studio project, and set `checked_on` to today's date (`YYYY-MM-DD`). Also add the chosen `llm.judge_model` (and its entry under `llm.models`) once step 2 confirms a reliable judge model.
- **Exact click-path / file:**
  1. Open **Google AI Studio** -> select your free-tier project (no billing account) -> **API keys / Rate limits** and read RPM, RPD, and input TPM for `gemini-3.5-flash-lite`.
  2. Edit [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) under `llm.models.gemini-3.5-flash-lite` (`rpm`, `rpd`, `input_tpm`, `checked_on`).
- **Risk:** Low. If limits are lower than the placeholders (`15` RPM / `500` RPD), running without updating them can hit 429 quota errors once LLM tasks start in Phase 5+.
- **Rollback:** `git checkout -- config/limits.yaml`.

### 2. Run the four Gemini / Judge probe scripts
- **What:** Run probes 1-4 from `scripts/probes/` with `GEMINI_API_KEY` exported in your shell (free-tier project key). Note: `judge_json.py` requires either `llm.judge_model` set in `config/limits.yaml` (along with its `llm.models` entry) or `--model <candidate-judge-model>` on the command line (pass `--delay 4.5` if your RPM is ~15 so 20 calls stay under RPM).
- **Exact commands:**
  ```sh
  export GEMINI_API_KEY="your-key-here"
  uv run python scripts/probes/function_calling.py
  uv run python scripts/probes/json_schema.py
  uv run python scripts/probes/tools_and_schema.py
  uv run python scripts/probes/judge_json.py --model <gemma-4-model-id> --delay 4.5
  ```
- **Risk:** Minimal free-tier quota usage (1 request for `json_schema`, 1-2 for `tools_and_schema`, 2 for `function_calling`, 20 for `judge_json` — 24-25 requests total). No private or user data is sent.
- **Rollback:** No repository state is modified by running the probes; if `tools_and_schema` fails, keep Decision 3 (`final_answer` as a tool) unchanged. If the hosted judge fails 20/20 JSON, switch `judge_model` to a small local Ollama model and record why in `docs/DECISIONS.md`.

### 3. Run the Ashby and Greenhouse board probes
- **What:** Run probes 5-6 against one public board token each from companies you plan to list in `config/boards.yaml`. The scripts print only field names and counts, never posting text.
- **Exact commands:**
  ```sh
  uv run python scripts/probes/ashby_id.py <ashby-board-token>
  uv run python scripts/probes/greenhouse_first_published.py <greenhouse-board-token>
  ```
- **Risk:** Sends 1 polite `GET` request per script to public ATS endpoints with `User-Agent` pointing to the repo URL.
- **Rollback:** Read-only requests; no local state changed.

### 4. Paste probe results into `docs/DECISIONS.md`
- **What:** Each probe prints a summary line followed by a formatted Markdown table row (`| <Probe> | <Result> | <YYYY-MM-DD> |`). Paste each printed row into the `## Phase 0 probe results` table in [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md) (replacing the corresponding `TBD` row), and update Decision 1 / Decision 3 / `config/limits.yaml` if a probe changes them.
- **Exact location:** [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md) under `## Phase 0 probe results`.
- **Risk:** Low (documentation-only update).
- **Rollback:** `git checkout -- docs/DECISIONS.md`.

---

## Phase 1 (T11): Real board list, `boards check`, first ingest, eyeball check, and 50-pair dedup check

Order: complete steps 1–6 locally against your Postgres database after Phase 0 is complete and before freezing any eval corpus. Note: `config/boards.yaml` and `eval/labels/dedup_pairs.csv` contain your curated board list / hand labels (keep `config/boards.yaml` untracked or verify `.gitignore`; never commit posting text).

### 1. Fill `config/boards.yaml` (150–300 boards, India hirers marked)
- **What:** Copy [config/boards.example.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/boards.example.yaml) to `config/boards.yaml` and populate it by hand from career pages you would actually apply to (targeting at least 100–300 boards and ~15k–30k active postings across `greenhouse`, `ashby`, and `lever`, marking `hires_in_india: true` where applicable). Remove or comment out the `hn:` section until Phase 5 (T22 adds the Hacker News adapter; until then `boards check` reports `hn` as `ERROR` with `No adapter registered for source 'hn'`). Also fill `config/fx.yaml` if you want non-INR salaries converted during extraction.
- **Exact commands / file:**
  ```sh
  cp config/boards.example.yaml config/boards.yaml
  # Edit config/boards.yaml with hand-picked tokens from Greenhouse / Ashby / Lever career URLs
  ```
- **Risk:** Low. `config/boards.yaml` stays local (never enumerate tokens automatically per `docs/SOURCES.md`).
- **Rollback:** `rm -f config/boards.yaml` (or edit out offending board entries).

### 2. Run `jobmatch boards check` to validate every token
- **What:** Probe every enabled board in `config/boards.yaml` once (respecting the 1 s per-host delay and 120 s Ashby timeout) and verify there are no dead tokens (`404`/`410`) or unexpected payload errors before ingesting.
- **Exact command:**
  ```sh
  uv run jobmatch boards check
  ```
- **Risk:** Sends 1 polite `GET` request per board (plus pagination for Lever) with `User-Agent` pointing to the repo URL. Exits non-zero if any board is `dead` or `error`; remove or fix dead tokens in `config/boards.yaml` and re-run until `dead=0 error=0`.
- **Rollback:** Edit or remove failing tokens in `config/boards.yaml`.

### 3. Download ONNX embedding model files (if not already present) and run the first real ingest
- **What:** Ensure `models/bge-small-en-v1.5/` has the SHA-verified ONNX model, ensure `DATABASE_URL` points to your running local Postgres (`make up && make migrate`), run the first real ingest (`make ingest`), and run the worker to drain the queued `extract`, `embed`, and `dedup` jobs.
- **Exact commands:**
  ```sh
  make models
  make ingest
  # Drain extract -> embed -> dedup jobs in a worker process (stop with Ctrl-C / SIGTERM once idle)
  uv run python -m jobmatch.worker
  ```
- **Risk:** Fetches every board once (~150–300 polite HTTP requests spaced by 1 s per host) and inserts postings into your local database. Verify counts reach at least 15k active postings from 100+ boards, and run `make ingest` a second time to confirm `inserted=0 changed=0 expired=0 queued=0`.
- **Rollback:** Truncate/reset local dev tables (`TRUNCATE sources, source_runs, postings, posting_extractions, posting_embeddings, lexeme_df, jobs RESTART IDENTITY CASCADE;`) or `docker compose down -v`.

### 4. Eyeball check 10 random postings per source against their live web pages
- **What:** Sample 10 random active postings from each ingested source (`greenhouse`, `ashby`, `lever`) in Postgres, open each posting's `url` in a browser, and verify by eye that `title`, `company`, `location_raw`, `posted_at`, redacted `description`, `apply_url`, and extracted filter columns (`remote_type`, `countries`, `cities`, `eligible_countries`, `salary_min_inr`/`salary_max_inr`, `skills`) match the live web page without garbled HTML, leaked emails/phones, or systematic extraction errors.
- **Exact SQL query to sample 10 IDs and URLs per source:**
  ```sh
  psql "$DATABASE_URL" -c "
    SELECT kind, id, title, company, location_raw, remote_type, countries, cities, salary_min_inr, url
    FROM (
      SELECT s.kind, p.*, row_number() OVER (PARTITION BY s.kind ORDER BY random()) AS rn
      FROM postings p
      JOIN sources s ON s.id = p.source_id
      WHERE p.status = 'active' AND s.kind IN ('greenhouse', 'ashby', 'lever')
    ) t
    WHERE rn <= 10
    ORDER BY kind, id;
  "
  ```
- **Risk:** Read-only inspection; catches adapter mapping or rules-extraction bugs before search and eval freeze.
- **Rollback:** N/A (read-only). If an adapter bug is found, fix the adapter, update affected postings, and re-run.

### 5. Hand-check 50 candidate duplicate pairs and measure dedup precision
- **What:** Export a deterministic sample of 50 candidate duplicate pairs outside `eval/labels/`, inspect the two URLs/titles/locations by hand, record `posting_id_a,posting_id_b,is_duplicate` (IDs and labels only — never posting text) into [eval/labels/dedup_pairs.csv](file:///Users/aravkapoor/job-match-engine-autopilot/eval/labels/dedup_pairs.csv), and measure precision.
- **Exact commands:**
  ```sh
  uv run jobmatch dedup pairs --sample 50 --out /tmp/dedup_pairs_to_check.csv
  # Inspect /tmp/dedup_pairs_to_check.csv and copy only (posting_id_a, posting_id_b, is_duplicate) to eval/labels/dedup_pairs.csv
  uv run jobmatch dedup precision
  ```
- **Risk:** Low. If precision is too low, raise `dedup.embedding_threshold` (`0.9`) or `dedup.minhash_threshold` (`0.8`) in [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) and record the change in [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md).
- **Rollback:** `rm -f eval/labels/dedup_pairs.csv` or revert threshold changes in `config/limits.yaml`.
