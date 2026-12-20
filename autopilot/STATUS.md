# Autopilot status

Updated 20/12/2026, 5:15:17 pm. 15 of 31 done, 0 blocked.

| Task | Phase | What | Status | Notes |
|---|---|---|---|---|
| T01 | 0 Setup | Project skeleton, config, logging, Makefile | done | Final check on 031540d. Ran autopilot/verify.sh: ruff check, ruff format --check, mypy strict (10 files) and pytest (16 passed) all pass. uv.lock is committed. make check runs exactly those four commands in order. In a scratch copy with a bad file added, it failed (make exit 2) at the first step and |
| T02 | 0 Setup | Database layer, first migration from db/schema.sql, and CI | done | Final check. Ran autopilot/verify.sh: ruff, mypy, migrations up/down/up and 34 tests all passed. Read the diff against the acceptance lines. The migration is explicit DDL with a full downgrade. tests/test_db_schema.py snapshots tables, columns, indexes, constraints, functions and extensions from the |
| T03 | 0 Setup | Phase 0 probe scripts and phase report | done | Ran autopilot/verify.sh (ruff, mypy, migrations, 55 tests, all pass). Ran all 6 probe CLIs: --help works, and each refuses with exit 2 and a clear message when the key or board token is missing. Read the diff: probes read the model from config/limits.yaml, the judge probe refuses if judge_model is n |
| T04 | 1 Ingestion | Normalise, redact and hash postings | done | Final check on ec128ee. Ran autopilot/verify.sh: ruff, mypy, migrations up/down/up and 132 pytest all pass. Read the full diff since bb3b3e5 (models/posting.py, privacy/redact.py, ingest/normalize.py, tests, .gitignore). Acceptance 1: test_html_to_text_double_escaped_greenhouse, the paragraphs/lists |
| T05 | 1 Ingestion | Source adapters: protocol, polite HTTP client, Greenhouse, Ashby and Lever | done | Final check on 5eed95e. autopilot/verify.sh passes (ruff, mypy, migrations, 153 tests). I read the diff and tests against all 7 acceptance lines. The http tests use a real injected clock and assert exact sleeps: 0.75 s and 1.0 s spacing per host, Retry-After of 4 and an HTTP-date giving [4.0, 7.0],  |
| T06 | 1 Ingestion | Idempotent upsert, source runs and safe expiry | done | Final check on 61483e6. verify.sh passes: ruff, format, mypy strict on 43 files, migrations up/down/up, 178 tests. I read the whole diff since 12fd030 (ingest.sql, upsert.py, expire.py, runs.py, pool.py, the tests, DECISIONS #18-20, WHAT_BROKE). Acceptance tests 1-7 run run_board_ingest against real |
| T07 | 1 Ingestion | Job queue, worker and daily schedule | done | Final check on 1e8e01a. verify.sh green (215 tests, ruff, mypy, migrations). Checked on a throwaway Postgres beyond the suite: (1) 4 real worker processes drained 1200 jobs, each run exactly once; on the DB-clock path a 16-min lock was reclaimed (attempt 2) and a 14-min one was not. (2) Handler erro |
| T08 | 1 Ingestion | Rules extractor and field precedence | done | Passed by the author (DECISIONS #30). verify.sh passes on ae7a07c (579 tests). Attempt 7 fixed all six findings of the last Sonnet check, only added test rows, and was spot-checked on about 140 attack inputs and 50 ordinary titles and skill sentences. Known limitations are in autopilot/evidence/T08. |
| T09 | 1 Ingestion | ONNX embedder with pinned model files | done | Final check at 363fbce. verify.sh green (601 passed); pinned file SHA-256s on disk match config; all real-model tests ran here, and in a git-archive copy without models/ all 6 skip with a reason. Own end-to-end run on throwaway Postgres: 37 postings (script tag, injection text, C++/C#/.NET, Hindi/Ja |
| T10 | 1 Ingestion | Deduplication with MinHash and embedding check | done | Final check on 5630c6a. I ran autopilot/verify.sh myself: lint, mypy on 79 files, alembic up/down/up, 616 tests passed, hard-rule script clean. tests/test_dedup.py: 15 passed on a throwaway Postgres. Acceptance 1: the merge test uses near-identical text (one word differs) at Examplecorp and 'Example |
| T11 | 1 Ingestion | Ingest command, boards check, dev seed, and Phase 1 report | done | Final check at 47d95fe. verify.sh green (629 tests). On a throwaway Postgres, with my own fixtures through 'jobmatch ingest --fixtures' and the real worker: identical rerun inserted/changed/queued 0; both earlier bugs fixed (expire -> purge at 15d -> reappear unchanged -> re-embedded; workplaceType  |
| T12 | 2 Search | Search core: full-text and vector retrieval, filters, RRF fusion, the search service and reasons | done | Ran verify.sh myself: ruff, mypy (103 files), migrations up/down/up, 654 passed. Ran each tests/test_search_*.py file against a throwaway Postgres. Read the diff. fulltext: OR-joined norm_tech lexemes through quote_literal::tsquery, lexeme_df pruning that falls back to the rarest term. vector: SET L |
| T13 | 2 Search | API service: keys, auth, errors, health, search and admin | done | Final check. verify.sh passed on 6844670 (ruff, mypy, migrations up/down/up, 665 tests). I read the diff: the api/ modules, api.sql, the new api: keys in limits.yaml (existing values unchanged), DECISIONS #37 and tests/test_api_service.py. Each acceptance line has a real test on the throwaway DB. (1 |
| T14 | 2 Search | Web pages: sign-up, search, job card and job page | done | All 6 acceptance lines met. verify.sh: 676 tests. Live check at 360/1280, JS off and on: sign-up, key once (gone on reload), HttpOnly+Lax cookie, plain POST / with JS off, HTMX with JS on, min_salary 1220001 submits, hostile title/company/location/skill/description ran no script, javascript: URLs dr |
| T15 | 2 Search | Dockerfile, Caddy, backup and restore, query plans, and Phase 2 report | todo |  |
| T16 | 3 Eval v0 | Corpus snapshot, synthetic smoke corpus, and pooling for blind labelling | todo |  |
| T17 | 3 Eval v0 | Streamlit labelling app | todo |  |
| T18 | 3 Eval v0 | Metrics, statistics, systems, make eval, and Phase 3 report | todo |  |
| T19 | 4 Rerank and gate | Cross-encoder reranking with a time budget, and the HNSW recall sweep | todo |  |
| T20 | 4 Rerank and gate | CI eval gate, and Phase 4 report | todo |  |
| T21 | 5 LLM extraction | LLM client, shared quota, cache and call log | done | Read the diff 181285f..HEAD (llm/base, gemini, fake, quota, cache, call_log, llm.sql, config, tests). verify.sh: 410 passed, ruff/mypy/migrations clean. Checked the google-genai 3.9.0 citations in .venv: response_json_schema and thinking_config are fields on GenerateContentConfig, AFC defaults on un |
| T22 | 5 LLM extraction | LLM extractor in batches of 8, and the Hacker News adapter | todo |  |
| T23 | 5 LLM extraction | Extraction eval and filter eval, and Phase 5 report | todo |  |
| T24 | 6 Profiles | Profiles, local resume parsing that stores nothing, erasure, export and the privacy page | todo |  |
| T25 | 6 Profiles | Feedback, feedback shift, recommendations and cold start | todo |  |
| T26 | 7 Agent | Agent tools and the tool loop | todo |  |
| T27 | 7 Agent | Answer validation, memory, chat endpoints and chat page | todo |  |
| T28 | 7 Agent | Agent eval and judge harness, and Phase 7 report | todo |  |
| T29 | 8 Scale and launch | 100k benchmark | todo |  |
| T30 | 8 Scale and launch | Operator extras: metrics endpoint, status page and MCP server | todo |  |
| T31 | 8 Scale and launch | Final pass: README honesty, runbooks, release queue, and Phase 8 report | todo |  |
