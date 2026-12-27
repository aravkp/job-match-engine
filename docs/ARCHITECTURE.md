# Architecture

## Overview

```mermaid
flowchart LR
  subgraph ingest [Ingestion, daily, worker process]
    S[Greenhouse / Ashby / Lever / HN] --> N[Normalise, redact, hash]
    N --> U[(postings)]
    U --> Q[[jobs queue in Postgres]]
    Q --> E[Embed: ONNX, CPU]
    Q --> X[Extract: rules, then Gemini in batches of 8]
    Q --> D[Dedup]
    E & X & D --> U
  end
  subgraph online [Search path, api process, no LLM]
    R[Query or profile text] --> F[Full-text top 100]
    R --> V[HNSW top 100]
    F & V --> RRF[RRF fusion] --> CE[Cross-encoder top 40] --> B[Feature blend + reasons] --> O[Results]
  end
  U --> F & V
  subgraph agent [Agent, api process]
    C[Chat] --> L[Tool loop, max 4 model calls] --> G[Validate answer and citations] --> A[Answer]
  end
  L -- search_jobs --> R
```

Two processes share one image: `api` (FastAPI) and `worker` (scheduler plus queue consumer). Postgres is the only stateful service.

## Modules

```
src/jobmatch/
  config.py            loads config/*.yaml and .env; the only place that reads them
  logging.py           JSON log lines with request_id; refuses field names that carry user text
  probes.py            shared helpers for the Phase 0 probe scripts in scripts/probes/
  worker.py  cli.py  mcp_server.py
  db/                  pool.py, sql.py (loads queries/*.sql), migrations/env.py, migrations/versions/0001_initial_schema.py
  models/              Pydantic at the boundaries: posting.py, extraction.py, profile.py, search.py, agent.py
  ingest/              adapters/{base,greenhouse,ashby,lever,hn,smartrecruiters,recruitee,jobicy}.py, http.py (polite client), registry.py, boards.py,
                       normalize.py, upsert.py, runs.py, expire.py, dedup.py, maintenance.py, seed.py, fixtures.py
  queue/               jobs.py (claim, complete, retry with backoff, dead-letter), schedule.py (daily run)
  extraction/          rules.py, llm.py, batching.py, merge.py (precedence), skills.py
  embed/               onnx_encoder.py, templates.py, fetch.py (pinned model files), handler.py (embed jobs)
  search/              fulltext.py, vector.py, filters.py, fusion.py, rerank.py, features.py, service.py
  profile/             resume_parse.py, to_query.py, feedback.py
  llm/                 base.py (Protocol), gemini.py, fake.py, quota.py, cache.py, call_log.py
  agent/               loop.py, tools.py, validate.py, memory.py, chat.py
  privacy/             redact.py, accounts.py (erase, export, inactivity purge)
  ops/                 metrics.py (/metrics and /status), request_stats.py
  api/                 main.py, runtime.py, auth.py, limits.py, errors.py, schemas.py, resume_upload.py,
                       routes/{admin,agent,feedback,health,jobs,ops,profile,search,users,web,web_chat,web_profile}.py,
                       web/{view,profile_view}.py (Jinja templates + HTMX)
eval/                  snapshot.py, pool.py, label_app.py, retrieval.py, stats.py, report.py, gate.py, extraction.py,
                       agent_eval.py, judge.py; see docs/EVAL.md
bench/                 load_synthetic.py, latency.py, hnsw_recall.py, rerank_sweep.py, explain/capture.py, results/
```

`search/service.py` is the single entry point for ranking. The API, the agent tool and the eval harness all call it, so the eval measures what users get.

## Ingestion flow

1. Open a `source_runs` row. Fetch the whole board.
2. For each posting: HTML to text, remove contact details, normalise whitespace, compute `sha256(title | company | location | description | pay)`.
3. Upsert with `db/key_queries.sql`. Queue `embed` and `extract` only for new or changed rows.
4. If the run succeeded and the count is sane, run `mark_missing`.
5. After all boards: dedup, refresh `lexeme_df`, hard-delete embeddings of rows expired for over 14 days.

Embedding text: `title | company | skills | first ~400 tokens of description`. The template is part of the model's identity; changing it means a new `embedding_models` row, a backfill, a new partial index and a config switch.

Skills in that template come from the rules extractor at first. When the LLM fields are switched on, re-embed as a new model row so that both can be compared.

## Traps found before the build

These were checked on PostgreSQL 16 with pgvector 1.0.0 and 100k synthetic postings on a 2-core machine. The times show the shape of the problem and are **not results to quote**.

| Trap | What happened | What to do |
|---|---|---|
| `websearch_to_tsquery` joins terms with AND | A 10-word profile query matched 0 of 100,000 rows | Join with OR (`fts_search` in `key_queries.sql`) |
| OR queries rank every matching row | 1.9 s for a profile query, because "engineer" is in every row | Drop terms above `fts_max_df_ratio` using `lexeme_df`. With a 10% cap the same query took 0.15 s. Never drop all terms |
| `C++` and `C#` both become `c` | They match each other | `norm_tech()` on both documents and queries |
| Filtered HNSW without iterative scan | With a 25% filter, 100 requested, 23 returned | `hnsw.iterative_scan`. On by default in pgvector 1.0, **off in 0.8**, so set it explicitly |
| HNSW builds are not deterministic | After a rebuild on identical data, 7 of 40 queries returned a different top 100 | CI quality gates use exact search. HNSW recall is measured separately |
| `ON CONFLICT ... WHERE hash differs` | Skips unchanged rows, so `last_seen_at` goes stale and live jobs expire | Always update, and return `is_changed` |
| Distance threshold with iterative scan | pgvector's upgrade notes warn of a slowdown | Take top-k in a `MATERIALIZED` CTE, then filter by distance |
| Docker's 64 MB shared memory | Too small for parallel index builds | `shm_size` is set in `docker-compose.yml` |

`ts_rank_cd` is **not BM25**: it has no inverse document frequency. Always call that system "Postgres full-text". The BM25 comparison uses the `bm25s` Python package on the frozen corpus, so it needs no database extension. If BM25 clearly wins, consider `pg_textsearch` (PostgreSQL licence, self-hosted only) and record the decision.

## Ranking details

- **Fusion:** `score = sum(1 / (60 + rank))`. Ties break on posting id, so order is stable.
- **Challenger:** weighted sum of normalised scores, weight tuned on dev. Published work found this can beat RRF when a few labels are available.
- **Query prefix:** `bge-small-en-v1.5` expects `Represent this sentence for searching relevant passages: ` on queries only.
- **Profile to query:** a fixed template turns a profile into text for full-text and reranking, for example "Entry-level machine learning engineer. Skills: Python, PyTorch. Bengaluru, India or remote." The same text, plus the feedback shift, gives the embedding.
- **ONNX files are pinned by SHA-256.** Use fp32 by default; int8 only for a 512 MB host, after measuring the quality change. Int8 output can differ slightly between x86 and ARM.

## LLM access

`llm/base.py` defines two calls: `generate_structured(schema, prompt, purpose)` and `generate_with_tools(contents, tools, purpose)`. `fake.py` replays saved responses in tests.

Before every request, `quota.py` takes a Postgres advisory lock, counts `llm_calls` in the last 60 s and since midnight Pacific time, and then allows, delays or refuses according to the purpose budget. This keeps `api` and `worker` inside one shared limit. Only calls without user text are cached.

Notes for `google-genai` 3.9.0, read from the installed package (newer versions may differ):
- `generate_content` takes `response_mime_type="application/json"` and `response_json_schema=Model.model_json_schema()`. The docs page shows `response_format`, which this config class does not have.
- Disable automatic function calling explicitly, so that the loop below is in control.
- Do not send `temperature`, `top_p` or `top_k`. They are reported to be ignored on 3.5 Flash-Lite and to become errors later.
- Use `thinking_level`, not `thinking_budget`. Count `thoughts_token_count` in the logs.
- Valid JSON is not correct data. Always validate with Pydantic as well.

## Agent loop

This logic was run against the real SDK types with a fake model: normal path, bad citation then repair, plain-text reply, and giving up.

```python
def make_config(system, tools, force_final):
    if force_final:
        fc = types.FunctionCallingConfig(mode="ANY", allowed_function_names=["final_answer"])
    else:
        fc = types.FunctionCallingConfig(mode="AUTO")
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=tools)],
        tool_config=types.ToolConfig(function_calling_config=fc),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

async def run_turn(generate, execute, validate, contents, system, tools, max_calls=4):
    force_final = False
    for step in range(max_calls):
        force_final = force_final or step == max_calls - 1
        response = await generate(contents, make_config(system, tools, force_final))
        content = response.candidates[0].content
        contents.append(content)                 # unmodified: it carries thought signatures
        calls = [p.function_call for p in content.parts or [] if p.function_call]
        if not calls:
            contents.append(user_text("Reply by calling final_answer."))
            force_final = True
            continue
        final = next((c for c in calls if c.name == "final_answer"), None)
        if final:
            answer, problem = validate(final.args)
            if answer:
                return answer

        async def one(call):
            if call.name == "final_answer":
                return {"error": problem, "retryable": True}
            return await execute(call.name, call.args)   # returns errors as data, never raises

        results = await asyncio.gather(*(one(c) for c in calls))
        # exactly one response per call, same id, name and order
        contents.append(types.Content(role="user", parts=[
            types.Part(function_response=types.FunctionResponse(id=c.id, name=c.name, response=r))
            for c, r in zip(calls, results)]))
        force_final = force_final or final is not None
    return None                                  # caller shows the templated fallback
```

Also handle: no candidates or a safety block, more than 3 parallel calls (answer the extras with an error), timeouts, and quota refusal.

| Tool | Arguments | Returns |
|---|---|---|
| `search_jobs` | query, filters, k<=10 | id, title, company, location, remote type, salary or null, 300-character snippet |
| `get_job` | id | stored fields and the first 3,000 characters |
| `compare_jobs` | 2-4 ids | the same fields side by side |
| `explain_match` | id | computed feature values. No LLM |
| `update_preferences` | patch, evidence | new preferences. Rejected unless `evidence` is a substring of the current user message |
| `final_answer` | text, cited_job_ids, follow_up | ends the turn |

**History.** Earlier turns are sent as plain text (user message and final answer text with ids). Tool calls from earlier turns are not replayed, which keeps prompts short and avoids signature problems.

**Injection defence.** The real protection is what the tools cannot do: there is no URL fetching, no writing except preferences, and preference changes need a quote from the user. Delimiters and a system rule help, but count them as the weaker layer.

## Failure behaviour

| Failure | Result |
|---|---|
| One board down | Run marked failed, nothing expired, other boards continue |
| LLM quota gone or key missing | Extraction waits, rules values used, chat returns plain search results |
| Reranker over its time budget with batches still to run | Fused order returned, `degraded: ["rerank_timeout"]` |
| Another rerank is already running | Fused order returned at once, `degraded: ["rerank_busy"]` |
| Embedding model fails to load | `/readyz` fails; search falls back to full-text only |
| Database down | 503 with a request id |
