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
