# PRD: job matching engine

Version 1.0, 15 December 2026. Read `CLAUDE.md` first. Details live in `docs/`; this file says what to build, in what order, and how to tell it is done.

## 1. Problem

Students and early-career developers in India search for jobs across hundreds of separate company career pages. Keyword search misses relevant titles ("SDE I" against "Software Engineer, New Grad") and returns jobs they cannot take, such as "Remote (US only)".

The project also has a second purpose: it is a portfolio piece for an AI/ML engineering role at a job-matching company. Its main claim must be that **retrieval quality was measured honestly and improved step by step**.

## 2. Goals

| # | Goal | How we know |
|---|---|---|
| G1 | Better ranking than keyword search | nDCG@10 on the hand-labelled test set, with a confidence interval, for every system in the ablation table |
| G2 | Quality cannot silently regress | A pull request that worsens ranking fails CI |
| G3 | Postings stay current without manual work | 7 consecutive days of successful ingestion on the deployed service |
| G4 | The agent does not invent facts | Citation validity and unsupported-claim rate reported over 40 scenarios, 3 trials each |
| G5 | It is a real service | Public URL, running at $0, used by at least 5 people other than the author (stretch: 20) |

## 3. Non-goals

- **Polished UI.** Plain server-rendered pages are enough.
- **Applying to jobs for the user.** Link to the employer's page.
- **Millions of postings.** Benchmark at 100k and label anything beyond that as extrapolation.
- **LLM calls during search or ranking.** Free quota is too small, and search must work when the LLM is down.
- **Scraping sites that forbid it** (LinkedIn, Indeed, Naukri and similar).
- **Agent frameworks** (LangChain, CrewAI and similar), **Redis, Celery, Kubernetes.** Postgres and plain Python cover the need.

## 4. Users

- **Job seeker.** Searches, gives a profile by form or resume, saves and dismisses jobs, and asks the agent to refine results.
- **Author/operator.** Labels data, runs evals, watches ingestion.
- **Reviewer.** Opens the README for two minutes, checks the results table and tries the live link.

## 5. Constraints that shape the design

1. **$0 budget.** Every component has a free path (`docs/DEPLOY.md`).
2. **Gemini 2.5 Flash no longer exists as such.** Since 1 December 2026 calls to it are reported to be served by `gemini-3.5-flash-lite`. Target that model by name. The limit that matters is requests per day (about 500, unconfirmed), not per minute.
3. **Free-tier Gemini terms say not to submit personal information.** Resume text never goes to the LLM. Disclosure to the user does not change this.
4. **The free tier may not serve users in the EEA, Switzerland or the UK**, and the API may not be used in apps aimed at under-18s. Agent access needs an opt-in that confirms both (`docs/PRIVACY.md`).
5. **Free hosted Postgres is too small for the 100k benchmark.** That runs locally. The live service carries about 20-30k postings.
6. **Embeddings and reranking run on CPU** with ONNX Runtime. No PyTorch in the production image.

## 6. Requirements

P0 = the project is not done without it. P1 = planned. P2 = only if time remains.

### 6.1 Ingestion

- **P0. Adapters** for Greenhouse, Ashby and Lever behind one `SourceAdapter` protocol and a registry. Field-level notes are in `docs/SOURCES.md`.
  - [ ] Adding a source needs one new file and one registry entry.
  - [ ] Each adapter has tests against saved JSON responses; tests never use the network.
  - [ ] Each board is fetched at most once per run, with a 1 s delay per host, a descriptive User-Agent with a contact URL, and retry with backoff on 429/5xx.
- **P0. Idempotent upsert** keyed on `(source_id, external_id)` with a content hash, using `db/key_queries.sql`.
  - [ ] Running the same fetch twice reports 0 inserted and 0 changed, and queues no embedding or extraction work.
  - [ ] Only new or changed postings are re-embedded and re-extracted.
- **P0. Safe expiry.**
  - [ ] A posting expires only after it is missing from 2 consecutive successful runs of its own board.
  - [ ] A failed fetch, or one returning under 50% of the previous count, expires nothing and sets `expiry_skipped`.
  - [ ] A posting that reappears becomes active again.
- **P0. Deduplication.** MinHash over description shingles (threshold about 0.8) within the same normalised company, then an embedding-similarity check. Duplicates point to one `canonical_id`; search returns canonical rows only.
  - [ ] Precision is measured on 50 hand-checked pairs. The same job advertised in different cities is merged and the city lists are combined.
- **P0. Contact details removed** from posting text at ingest (emails, phone numbers).
- **P0. Daily schedule**, with a manual trigger. A missed day is caught up by the next run.
- **P1. Hacker News "Who is hiring"** adapter. Each top-level comment is one posting. This is the messy-text showcase for extraction.

### 6.2 Structured extraction

- **P0. Rules extractor** for every filter column (regex plus a skills dictionary). It runs on every posting, costs nothing, and is the baseline the LLM has to beat.
- **P0. LLM extractor** with a Pydantic schema, 8 postings per request, keyed by item id.
  - [ ] Each item is validated separately. Failed items are retried alone; if the whole batch fails to parse, it is split in half.
  - [ ] Salary and visa values carry an `evidence` quote. If the quote is not found in the posting, the value is dropped.
  - [ ] Results are cached on `(model, prompt_version, schema, content_hash)`. Re-running costs 0 requests.
  - [ ] When the daily budget is used up, work waits in the queue and the rules values stay in use.
- **P0. Precedence** per field: the source's own structured value, then the LLM, then rules. An LLM field is switched on only if its measured F1 beats the rules extractor on the labelled set.
- Fields: normalised title, role family, seniority, minimum years, remote type, countries, cities, **eligible countries**, salary (converted to annual INR using `config/fx.yaml`, a dated static table), visa sponsorship, skills.

### 6.3 Search and ranking

- **P0. Hybrid retrieval.** Postgres full-text and pgvector HNSW, 100 candidates each, fused with RRF (k=60) in Python.
  - [ ] A full profile turned into a query returns results from both retrievers. Full-text terms are joined with OR.
  - [ ] "C++", "C#" and ".NET" return different results.
  - [ ] Filters never shrink the result list below `k` while enough matching postings exist.
- **P0. Cross-encoder rerank** of the top 40 with a time budget. On timeout, return the fused order and record `rerank_timeout` in `degraded`.
- **P0. Filters:** remote type, country, city, seniority, minimum salary, "I can apply from". Unknown values are included by default and shown as "not stated"; the user can exclude them.
- **P0. Each result** has the posting id, title, company, location, source link, apply link, per-stage scores (debug flag only) and reasons built from features, for example "matches Python, SQL; asks for 3 years, you have 0". No LLM is involved.
- **P1. Feature blend** after reranking: skill overlap, seniority gap, location and eligibility match, recency. Weights are set on the dev split only. Each feature that stays must have its own row in the ablation table.
- **P2. Learned ranker:** logistic regression, then LambdaMART, cross-validated by query. Report as exploratory.

### 6.4 Profile and personalisation

- **P0. Form profile:** skills, years, seniority, locations, remote preference, salary floor.
- **P0. Resume profile, parsed locally.** PDF or pasted text, held in memory only, turned into the same form with rules. The user reviews and confirms it. The raw text and file are never stored, logged or sent anywhere.
- **P0. Feedback:** click, save, dismiss, apply, with the rank shown at the time.
- **P0. Feedback shift.** `adjusted = normalise(base + 0.75 * mean(saved, applied) - 0.15 * mean(dismissed))`. Weights are starting values, tuned on dev by simulated feedback.
- **P0. Cold start** is three tested cases: no profile (query only), form profile without feedback, profile with feedback. Each is an eval slice.

### 6.5 Agent

- **P0. Hand-written tool loop** with native function calling. At most 4 model calls per user turn and 3 parallel tool calls per step. Details in `docs/ARCHITECTURE.md`.
- **P0. Tools:** `search_jobs`, `get_job`, `compare_jobs`, `explain_match`, `update_preferences`, `final_answer`.
- **P0. Validated answers.** `final_answer` takes `{text, cited_job_ids, follow_up}`.
  - [ ] Every cited id was returned by a tool in this conversation.
  - [ ] Salary, company and location statements match the cited posting's stored fields.
  - [ ] One repair attempt, then a safe templated answer.
- **P0. Memory in Postgres:** the last 8 turns, plus a preferences record in which each value points to the message it came from. The user can view and delete it.
- **P0. Posting text is untrusted.** It is delimited as data, and it can never cause `update_preferences`. Ten injected postings are part of the eval.
- **P0. Degrades without quota.** Over budget, the chat shows normal search results and says the assistant is resting until the quota resets.

### 6.6 Evaluation (the centrepiece; full design in `docs/EVAL.md`)

- **P0.** Frozen corpus snapshot, hand-written queries, blind shuffled labelling, dev/test split.
- **P0.** `make eval` prints the ablation table with confidence intervals and writes JSON. It uses no LLM and no network.
- **P0.** CI gate on the dev split, using exact vector search.
- **P0.** Extraction eval, agent eval, judge calibration: run on demand or weekly, with cached model output.

### 6.7 Service

- **P0. Accounts without personal data.** Signing up returns a random key. No email or name. Only the hash is stored.
- **P0.** `DELETE /v1/me` removes everything tied to the user; `GET /v1/me/export` returns it.
- **P0.** Per-key rate limits, request ids, JSON logs without user text, health and readiness endpoints, typed errors.
- **P0.** LLM quota is tracked in Postgres and shared by `api` and `worker`. Every call is logged with tokens, latency and what it would cost on the paid tier.
- **P0.** Dockerfile (multi-architecture), compose, deployed with HTTPS, nightly off-machine backup, one tested restore.
- **P0.** A small web UI in the same app: search, job card, save/dismiss, profile, chat, privacy page.
- **P1.** `/metrics` and a one-page status view: ingestion per source, latency per stage, error rate, LLM use.
- **P2.** MCP server exposing `search_jobs` and `get_job`.

## 7. API

Auth is `Authorization: Bearer <key>`, or a cookie for the web pages (HttpOnly, Secure, SameSite=Lax). Errors are `{"error": {"code", "message", "request_id"}}`.

| Method and path | Purpose |
|---|---|
| `GET /healthz`, `GET /readyz` | Process is up; DB, models and last-ingest age are fine |
| `POST /v1/users` | `{is_adult, consent_version}` returns a key, shown once |
| `POST /v1/search` | `{query?, use_profile, filters, k<=50, debug}` returns results, `search_id`, `degraded` |
| `GET /v1/recommendations` | Profile-only ranking |
| `GET /v1/jobs/{id}`, `POST /v1/jobs/compare` | One posting; 2-4 side by side |
| `GET/PUT /v1/profile` | Read or replace the profile |
| `POST /v1/profile/resume` | Local parse, returns a draft profile, stores nothing |
| `POST /v1/feedback` | `{posting_id, kind, search_id, rank}` |
| `POST /v1/agent/opt-in` | Records the separate agent consent |
| `POST /v1/agent/chat` | `{conversation_id?, message}` returns a validated `AgentAnswer` |
| `GET/DELETE /v1/memory` | See or clear stored preferences |
| `GET /v1/me/export`, `DELETE /v1/me` | Data access and erasure |
| `POST /admin/ingest`, `GET /admin/runs`, `GET /metrics` | Operator only |

## 8. Build phases

About 10 weeks at 12-15 hours a week (an estimate). Do one phase at a time. A phase ends only when its exit checks pass.

**Already good enough to apply with: the end of Phase 4.** It has the live service, the eval and the CI gate. Phases 5-7 add the LLM and agent evidence.

### Phase 0: setup and unknowns (2-3 days)
Build: `pyproject.toml` (uv, ruff, mypy, pytest), package skeleton, config loading, first migration from `db/schema.sql`, CI running lint and tests, `Makefile`.
Settle section 10 by running small probe scripts and recording results in `docs/DECISIONS.md`.
Exit:
- [ ] `docker compose up -d db && make migrate test` works from a clean clone.
- [ ] `config/limits.yaml` holds the author's real AI Studio limits and the date read.
- [ ] Probe results are recorded: function calling, JSON schema output, judge model.

### Phase 1: ingestion (1.5 weeks)
Build: 6.1 without HN; the queue; the rules extractor; the ONNX embedder; `jobmatch boards check`.
Exit:
- [ ] At least 15k active postings from at least 100 boards.
- [ ] A second run changes nothing. Tests cover failure, partial fetch, expiry and reappearance.
- [ ] Ten random postings per source checked by eye against their web page.

### Phase 2: search, live on the internet (1 week)
Build: full-text, vector, RRF, filters, `/v1/search`, minimal search page, Dockerfile, deployment, daily schedule, backup.
Deploying now is deliberate: Oracle capacity is the least certain part of the plan, and daily history takes time to build up.
Exit:
- [ ] Public HTTPS URL. `/readyz` shows the last ingest age.
- [ ] `EXPLAIN (ANALYZE, BUFFERS)` for the key queries saved in `bench/explain/`.
- [ ] Three consecutive daily runs succeeded.

### Phase 3: eval v0, the "day 30" milestone (1 week)
**Order matters.** The author writes the queries, then the corpus is frozen, then pools are built, then the author labels.
Build: snapshot tool, pooling, Streamlit labeller, metrics, bootstrap, report.
Exit:
- [ ] 40 queries labelled (20 dev, 20 test), about 800 judgments.
- [ ] `make eval` prints the table for full-text, BM25, vector and hybrid with 95% intervals.

### Phase 4: reranking and the CI gate (1 week)
Build: cross-encoder, depth and latency sweep on the real host, HNSW recall sweep against exact search, CI gate.
Exit:
- [ ] The rerank row is in the table, with latency.
- [ ] A deliberately broken ranking makes CI fail (link the failed run in the README).

### Phase 5: LLM extraction (1 week)
Build: 6.2, HN adapter, extraction labels and eval, filter eval.
Exit:
- [ ] Per-field precision, recall and F1 for rules, LLM one at a time, and LLM in batches of 8.
- [ ] The retrieval effect of extracted fields is reported, even if it is zero.

### Phase 6: profiles and feedback (1 week)
Build: 6.4, accounts, erasure, privacy page, second labelling round to 75 queries (20 dev, 55 test).
Exit:
- [ ] Cold-start slices and simulated-feedback results in the table.
- [ ] A test proves resume text appears in no table, log line or outbound request.
- [ ] Self-agreement (weighted kappa) is reported.

### Phase 7: agent (1.5 weeks)
Build: 6.5, 40 scenarios, injection set, judge calibration.
Exit:
- [ ] Tool-call correctness, all-3-trials success rate, citation validity, unsupported-claim rate and injection success rate are reported.
- [ ] Judge true-positive and true-negative rates against the author's labels are reported.
- [ ] With the LLM key removed, search, recommendations and chat fallback still work.

### Phase 8: scale, hardening, launch (1.5 weeks)
Build: 100k benchmark, status page, restore drill, final test-split run, README, demo GIF, outreach to users.
Exit:
- [ ] Benchmark table separates measured from extrapolated numbers.
- [ ] README has no empty cells and every number links to a results file.

**If time runs short, cut in this order:** MCP server, learned ranker, LLM-reranker comparison, second embedding challenger, 20-user target, HN adapter. **Never cut:** frozen eval, intervals, CI gate, deployment, safe expiry, resume privacy.

## 9. Success metrics

Ranking figures are **hypotheses to test**, not promises. Publish the real result either way.

| Metric | Expectation or limit |
|---|---|
| Hybrid against best single retriever, nDCG@10 | At least equal |
| Adding the cross-encoder, nDCG@10 | +0.03 to +0.08 |
| HNSW recall@100 against exact search | >= 0.95 |
| First-stage search p95, about 30k postings | <= 300 ms |
| Full search p95 with rerank, on the live host | <= 2.5 s (revise after Phase 4) |
| Citation validity after repair | 100%, enforced in code |
| Unsupported factual claims in agent answers | <= 2% |
| Daily ingestion success, per board | >= 95% over 30 days |

## 10. Open questions

Blocking, settle in Phase 0:
1. Real RPM/RPD/TPM for `gemini-3.5-flash-lite` on the author's project. *(Author: read it in AI Studio.)*
2. Can function calling and a JSON response schema be combined on this model? The docs page we saw names only `gemini-3.1-pro-preview` and `gemini-3.5-flash`. The design does not need it. *(Probe.)*
3. Judge model: does Gemma 4 through the same API return valid JSON reliably? If not, use a small local model through Ollama. *(Probe.)*
4. Do Ashby jobs include an `id`? The docs do not list one. Fallback: last path segment of `jobUrl`. *(Probe with a real board.)*

Not blocking:
5. Is Oracle A1 capacity available in the author's home region? If not after 3 days of trying, deploy the fallback.
6. Does reranking 40 candidates meet the latency target on 2 ARM cores? If not, reduce depth to 20.
7. Is EmbeddingGemma's licence acceptable? Check before running it as a challenger.

## 11. Job post coverage

| The job post asks for | Where the repo proves it |
|---|---|
| Prompting, structured outputs | `extraction/`, per-field F1, batch-size experiment |
| Tool use, agents that remember context | `agent/`, `user_memory`, 40-scenario eval |
| Learning new tools from their docs | `docs/DECISIONS.md`: probes, version notes |
| Python backend, APIs | FastAPI service, OpenAPI page |
| SQL, PostgreSQL | `db/`, migrations, saved query plans |
| Embeddings, semantic search | `search/`, HNSW recall sweep, 100k benchmark |
| Retrieval, ranking, personalisation | Ablation table, feedback simulation |
| RAG, LLM evals | Grounded answers, calibrated judge |
| ML | Reranker comparison; learned ranker (P2) |
| Data that changes daily | Ingestion runs, expiry rules, status page |
| Docker, cloud deployment | Compose, multi-arch image, live URL |
| Reliability | CI gate, degradation tests, restore drill |
| "Prove it works with an eval you wrote" | `docs/EVAL.md`, `make eval` |
