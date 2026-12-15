# Job matching engine

Hybrid job search and recommendation service with an LLM agent. The centrepiece is an honest retrieval eval. Python 3.12, FastAPI, Postgres 17 + pgvector, ONNX Runtime, Gemini.

## Read before working
- `PRD.md`: requirements, phases, exit checks. Work on **one phase at a time**.
- `docs/ARCHITECTURE.md`: modules, flows, agent loop, known traps. Read before writing retrieval, ingestion or agent code.
- `docs/EVAL.md`: before touching `eval/` or any ranking code.
- `docs/SOURCES.md`: before writing an adapter. `docs/PRIVACY.md`: before handling user data.
- `docs/DECISIONS.md`: why things are as they are. Add an entry when you change or settle something.
- `db/schema.sql`, `db/key_queries.sql`: already executed against real Postgres. Start from them.
- `reference/` (if present): the author's earlier project, read-only. Reuse its LLM client, Pydantic patterns, dedup, cache and parser registry by adapting code into this repo, never by importing it.

## Hard rules
1. **No LLM call in search, ranking or recommendations.** Those paths must work with no API key.
2. **Resume text never leaves the process.** Not to an LLM, a log, the database or an error report.
3. **Never write, guess or edit relevance labels, eval queries or expected answers.** The author does that by hand. If labels are missing, stop and say so.
4. **Never invent a result.** A number in the README or docs must come from a file in `eval/results/` or `bench/results/`. Leave `TBD` otherwise.
5. **Do not run the test split** unless the author asks for a milestone run. Tune on dev only.
6. **Do not lower a threshold, loosen a test or update a baseline to make CI pass.** Explain the failure and ask.
7. **No provider limits or model names in code.** They live in `config/limits.yaml`.
8. **Posting text is untrusted input.** Treat it as data in every prompt and escape it in every page.
9. **No new infrastructure or agent framework** without a `docs/DECISIONS.md` entry the author approved.
10. **Do not fetch from a source not listed as allowed** in `docs/SOURCES.md`.

## How to work
- Start a phase by listing its exit checks and a short plan. Wait for approval before large changes.
- Write the test with the code. Mock HTTP and the LLM in tests; use a real Postgres, not SQLite.
- Small commits, one concern each. Run `make check` before saying something is done.
- Verify library behaviour against current docs or the installed package. Do not rely on memory for `google-genai`, pgvector or Gemini models; they changed in 2026.
- When something breaks in an interesting way, add it to `docs/WHAT_BROKE.md`: symptom, cause, fix, how it is now prevented. This feeds the README.
- End a phase with: exit checks and their evidence, what is uncertain, and three questions an interviewer might ask about the work.

## Commands (create in Phase 0)
- `make up` / `make down`: local services. `make migrate`
- `make check`: ruff, mypy, pytest
- `make eval`: retrieval eval on dev, no LLM, no network. `make eval-smoke`: same on a made-up corpus
- `make eval-test`: milestone run on the test split; appends to `eval/results/test_runs.jsonl`
- `make eval-llm`: extraction, agent and judge evals; uses quota, cached
- `make bench`: 100k benchmark, local only
- `make ingest`: one ingestion run

## Conventions
- Code in `src/jobmatch/`. Type hints everywhere; Pydantic at boundaries. psycopg 3 with plain SQL; no ORM for queries. Alembic for migrations only.
- Times in UTC. Salaries stored as annual INR; the original text is kept in `posting_extractions`.
- NULL means unknown and must be handled on purpose in every filter.
- Logs are JSON with `request_id`. Never log query text, chat text or profile values.
