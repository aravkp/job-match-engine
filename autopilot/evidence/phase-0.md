# Phase 0 Report: Setup and Unknowns

Scope covered by Tasks T01, T02, and T03 on branch `autopilot/build` (unattended run without `GEMINI_API_KEY`, Docker, network access to ATS boards, or a GitHub remote).

## Exit Checks (PRD.md §8 Phase 0 & §10)

### 1. `docker compose up -d db && make migrate test` works from a clean clone
- **Code & automation ready:**
  - Package/tooling skeleton in [pyproject.toml](file:///Users/aravkapoor/job-match-engine-autopilot/pyproject.toml), [uv.lock](file:///Users/aravkapoor/job-match-engine-autopilot/uv.lock), [Makefile](file:///Users/aravkapoor/job-match-engine-autopilot/Makefile), and [.github/workflows/ci.yml](file:///Users/aravkapoor/job-match-engine-autopilot/.github/workflows/ci.yml).
  - Alembic initial migration [0001_initial_schema.py](file:///Users/aravkapoor/job-match-engine-autopilot/src/jobmatch/db/migrations/versions/0001_initial_schema.py) verified against throwaway Postgres (`upgrade head -> downgrade base -> upgrade head`), exact table/column/index/constraint/function/extension parity with [db/schema.sql](file:///Users/aravkapoor/job-match-engine-autopilot/db/schema.sql) in [tests/test_db_schema.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_db_schema.py), and named queries in [tests/test_db_queries.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_db_queries.py).
  - Full `autopilot/verify.sh` gate passes against throwaway Postgres 18.3 / pgvector 0.8.1.
- **needs the author:** Run `docker compose up -d db && make migrate test` locally from a clean clone against Docker's `pgvector/pgvector:1.0.0-pg17` container (Docker is not available in the unattended environment), and confirm the first GitHub Actions CI run passes green (see [autopilot/RELEASE-QUEUE.md](file:///Users/aravkapoor/job-match-engine-autopilot/autopilot/RELEASE-QUEUE.md)).

### 2. `config/limits.yaml` holds the author's real AI Studio limits and the date read
- **Code & config ready:**
  - Typed Pydantic loader and validator in [src/jobmatch/config.py](file:///Users/aravkapoor/job-match-engine-autopilot/src/jobmatch/config.py) tested in [tests/test_config.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_config.py).
  - [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) holds the schema and unconfirmed placeholder values (`rpm: 15`, `rpd: 500`, `input_tpm: 250000`, `checked_on: null`, `judge_model: null`).
- **needs the author:** Read the real RPM, RPD, and input TPM for `gemini-3.5-flash-lite` in Google AI Studio for your project and fill them into `config/limits.yaml` along with `checked_on`, and configure `llm.judge_model` (plus its entry in `llm.models`) once probed (see [autopilot/RELEASE-QUEUE.md](file:///Users/aravkapoor/job-match-engine-autopilot/autopilot/RELEASE-QUEUE.md)).

### 3. Probe results are recorded: function calling, JSON schema output, judge model (and §10 unknowns)
- **Scripts & offline tests ready:**
  - Six standalone probe scripts in `scripts/probes/` with shared helpers in [src/jobmatch/probes.py](file:///Users/aravkapoor/job-match-engine-autopilot/src/jobmatch/probes.py):
    1. [function_calling.py](file:///Users/aravkapoor/job-match-engine-autopilot/scripts/probes/function_calling.py) — two-step function call and `FunctionResponse` round-trip (preserving candidate `Content` unmodified for thought signatures).
    2. [json_schema.py](file:///Users/aravkapoor/job-match-engine-autopilot/scripts/probes/json_schema.py) — `response_json_schema` + `response_mime_type="application/json"` validated via Pydantic.
    3. [tools_and_schema.py](file:///Users/aravkapoor/job-match-engine-autopilot/scripts/probes/tools_and_schema.py) — combined `tools` and `response_json_schema`.
    4. [judge_json.py](file:///Users/aravkapoor/job-match-engine-autopilot/scripts/probes/judge_json.py) — 20-trial JSON reliability probe against the judge model.
    5. [ashby_id.py](file:///Users/aravkapoor/job-match-engine-autopilot/scripts/probes/ashby_id.py) — checks `id` presence on an Ashby job-board response, printing field names and counts only.
    6. [greenhouse_first_published.py](file:///Users/aravkapoor/job-match-engine-autopilot/scripts/probes/greenhouse_first_published.py) — checks `first_published` presence on a Greenhouse list response, printing field names and counts only.
  - All 6 scripts verified offline in [tests/test_probes.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_probes.py) against a fake `google-genai` client and `respx`-mocked HTTP (pass/fail cases, `--help`, missing key/token refusal, no model names in `scripts/` or `src/`, and no posting text printed).
- **needs the author:** Run all 6 probes with your `GEMINI_API_KEY` and one public board token per ATS, then paste the printed Markdown rows into `## Phase 0 probe results` in [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md) (see [autopilot/RELEASE-QUEUE.md](file:///Users/aravkapoor/job-match-engine-autopilot/autopilot/RELEASE-QUEUE.md)).

## What Is Uncertain
1. **Real free-tier quotas for `gemini-3.5-flash-lite`:** Placeholder values (`15` RPM / `500` RPD / `250000` input TPM) are unconfirmed until read in AI Studio; lower real quotas would shrink the daily extraction/agent budgets in `config/limits.yaml`.
2. **SDK / model behavior on live endpoints:**
   - Whether `gemini-3.5-flash-lite` accepts `tools` and `response_json_schema` together (`tools_and_schema.py`). Decision 3 (`final_answer` as a tool) already avoids depending on it, so failure is non-blocking.
   - Whether the chosen hosted judge model (e.g. Gemma 4 via the Gemini API) supports `response_json_schema` and passes 20/20 valid JSON (`judge_json.py`), or requires falling back to a local Ollama model.
   - Live ATS payload shapes: whether Ashby boards return `id` (`ashby_id.py`) or require the `jobUrl` fallback, and whether Greenhouse list responses return `first_published` (`greenhouse_first_published.py`) or leave `posted_at = NULL`.
3. **Database & CI environment parity:** Local unattended verification ran against Postgres 18.3 / pgvector 0.8.1 (with explicit `hnsw.iterative_scan` handling per Decision 16), whereas CI and `docker-compose.yml` use `pgvector/pgvector:1.0.0-pg17`. Docker clean-clone startup and GitHub Actions (`actions/checkout@v4`, `astral-sh/setup-uv@v5`) remain unexecuted until pushed/run by the author.

## Three Questions an Interviewer Might Ask
1. **Why write Phase 0 probe scripts and lock down `google-genai` request shapes (`response_json_schema`, disabling automatic function calling, omitting `temperature`/`top_p`/`top_k`, preserving candidate `Content`) before writing the LLM client or agent?**
   - SDK types and model constraints changed in 2026 (`response_format` vs `response_json_schema`, `thinking_level` vs `thinking_budget`, opaque thought signatures on tool calls, and `temperature` deprecation on `gemini-3.5-flash-lite`). Encoding those exact SDK shapes in minimal 1–20 request probes—and checking them against the installed `.venv` types and fake responses—surfaces breaking assumptions before building extraction batching and the multi-turn agent loop on top.
2. **Why did you enforce `final_answer` as a tool in Decision 3 instead of relying on `tools` + `response_json_schema`, and how does the `tools_and_schema` probe test that choice?**
   - Official docs only listed combined tools and JSON schema for other Gemini models, so relying on that combination could break at runtime on `gemini-3.5-flash-lite`. Using `final_answer` as a declared function gives us a typed tool schema for the final answer (and lets us force `mode="ANY", allowed_function_names=["final_answer"]` on repair or final step) without needing combined `tools` + `response_json_schema`. The probe lets us verify empirically in 1–2 requests whether we ever want to revisit Decision 3.
3. **Your local Postgres is 18.3 with pgvector 0.8.1, while production/CI uses Postgres 17 with pgvector 1.0.0. What concrete bug does that version difference cause and how did you prevent it in Phase 0?**
   - In pgvector 0.8.1 `hnsw.iterative_scan` defaults to `off`, causing filtered HNSW queries (`WHERE ... ORDER BY embedding <=> ... LIMIT 100`) to under-return rows once a filter eliminates candidates inside `ef_search`; pgvector 1.0.0 defaults it to `strict_order`. Explicitly setting `hnsw.ef_search` and `hnsw.iterative_scan = 'strict_order'` inside the query transaction (`set_hnsw_search_params()`) and verifying schema parity in CI on `pgvector:1.0.0-pg17` prevents silent recall drops between dev and prod.
