# Decisions

One entry per decision: what, why, what would change it. Claude Code adds entries here as the build goes on.

| # | Decision | Why | Revisit if |
|---|---|---|---|
| 1 | `gemini-3.5-flash-lite` for all LLM work | Google's replacement for 2.5 Flash. [Supports function calling and structured outputs](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) | Its own limits or quality are worse than 3.1 Flash-Lite |
| 2 | `generate_content`, not the Interactions API | The loop and state stay in our code. The SDK still supports it | Google announces its removal. Newer docs lead with Interactions |
| 3 | `final_answer` as a tool | Avoids relying on combined tools and JSON schema, which the docs name for other models | Phase 0 probe shows the combination works here |
| 4 | Resumes are parsed locally with rules | Free-tier terms forbid personal information | Billing is on and users consent |
| 5 | Postgres for data, vectors, full-text, queue and quota | One service to run, back up and explain | Measured limits at real load |
| 6 | pgvector 1.0.0, `halfvec(384)`, partial index per model | Half the storage of `vector`; models can be swapped without downtime | HNSW recall against exact search is under 0.95 |
| 7 | `bge-small-en-v1.5` | MIT licence, 384 dimensions, light on CPU | A challenger wins by more than noise on our test set |
| 8 | `ms-marco-MiniLM-L6-v2` reranker | Small, Apache-2.0. One CPU benchmark took 2.2 s for 40 candidates, against 32.6 s for bge-reranker-v2-m3 | Phase 4 sweep |
| 9 | RRF with k=60 | No training needed. The original paper found the exact k not critical | A weighted sum tuned on dev wins on test |
| 10 | `bm25s` for the BM25 row | Real BM25 without a database extension | BM25 wins clearly; then consider `pg_textsearch` |
| 11 | CI gate uses exact search on dev | HNSW rebuilds change results; using test for daily checks would spend it | |
| 12 | Human labels are the only ground truth | LLM judging of an LLM-assisted system is circular. Soboroff (arXiv:2409.15133) argues against it | |
| 13 | Eval harness written by hand, `ranx` for metrics | It is the point of the project | |
| 14 | Jinja + HTMX pages inside the API | One container, works on phones, fits 512 MB. Streamlit is used only for the labelling app | |
| 15 | Accounts are a random key | Nothing to leak, no email service needed | Users keep losing keys |
| 16 | Local Postgres 18.3 + pgvector 0.8.1 vs prod/CI Postgres 17 + pgvector 1.0.0 (`pgvector/pgvector:1.0.0-pg17`); write PG17-compatible SQL and always set `hnsw.iterative_scan = strict_order` explicitly | Postgres.app locally is 18.3 with pgvector 0.8.1, while CI and production use `pgvector/pgvector:1.0.0-pg17`. In pgvector 0.8.1 `hnsw.iterative_scan` defaults to `off` (causing filtered HNSW queries to return fewer than `k` rows), whereas pgvector 1.0 defaults it to `strict_order`. Setting both `hnsw.ef_search` and `hnsw.iterative_scan` via `set_hnsw_search_params()` in the query transaction and keeping DDL/SQL compatible with PG 17+ keeps behaviour identical across both environments | Local dev upgrades to pgvector 1.0+ or production moves to Postgres 18 |
| 17 | Run-scoped `PoliteHttpClient` enforces once-per-run board claims via `claim_board(kind:token)` and adapters emit cleaned plain text in `RawPosting` | Separates board-level single-fetch enforcement from multi-request pagination (e.g. Lever `skip`/`limit` and retries on 429/5xx). Unescaping/stripping HTML in adapters ensures adapter outputs are immediately usable while `normalize_posting()` remains idempotent for PII redaction and hashing | A future adapter needs per-page or incremental cursor state across runs |
| 18 | Key pending `extract`/`embed` jobs by `posting:<id>:<content_hash_hex>` and treat partial normalization runs as `partial` with `expiry_skipped=True` | Including `content_hash_hex` in `jobs.dedupe_key` dedupes identical pending work via `jobs_pending_key_idx` without dropping re-extraction/re-embedding if a posting updates while an older job is `running`. Marking partially-normalized fetches `partial` preserves valid rows while blocking `mark_missing` so failed normalizations never expire live jobs | A downstream worker prefers coalescing all content versions per `posting_id` |
| 19 | Take the expiry baseline from the last `source_runs` row with `status = 'success' AND expiry_skipped = false`, and skip expiry on 0-fetch runs when no baseline exists | A run blocked by `min_fetch_ratio_for_expiry` (or an empty 0-fetch before any trusted baseline, e.g. after `partial` runs) must not overwrite the baseline; otherwise 3+ consecutive empty fetches or repeated `<50%` fetches would compare against the shrunk count and expire live postings | A genuine permanent shrink of more than 50% (or dropping to 0 open roles) requires the author to act manually (reset baseline or expire stale postings) |

## Phase 0 probe results

| Probe | Result | Date |
|---|---|---|
| RPM / RPD / input TPM for `gemini-3.5-flash-lite` | TBD | |
| Function calling returns a call and accepts its response | TBD | |
| `response_json_schema` output validates with Pydantic | TBD | |
| Tools and JSON schema together | TBD | |
| Judge model returns valid JSON on 20 of 20 tries | TBD | |
| Ashby job objects include `id` | TBD | |
| Greenhouse list includes `first_published` | TBD | |
