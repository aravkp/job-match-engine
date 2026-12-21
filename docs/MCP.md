# Operator views and the MCP server

## `/metrics` and `/status`

Both are for the operator only. They need the admin key (`ADMIN_API_KEY`) in an `X-Admin-Key` header or as
`Authorization: Bearer <key>`. Never put the key in a URL.

```bash
curl -s -H "X-Admin-Key: $ADMIN_API_KEY" http://localhost:8000/metrics
```

`/metrics` is in Prometheus text format. A Prometheus scrape job sets the header with `authorization: {credentials: ...}`.

| Group | Metrics |
|---|---|
| Ingestion | `jobmatch_ingest_runs_total{source,status}`, `jobmatch_ingest_last_success_age_seconds{source}`, `jobmatch_ingest_source_enabled{source}` |
| Search latency | `jobmatch_search_stage_latency_ms{stage,quantile}` (p50 and p95 over the last 24 hours, from `search_logs`), `jobmatch_search_stage_samples{stage}` |
| Errors | `jobmatch_http_requests_total{status_class}`, `jobmatch_http_error_ratio` (5xx share) |
| LLM | `jobmatch_llm_calls_today{purpose,status}`, `jobmatch_llm_tokens_today{purpose,kind}`, `jobmatch_llm_budget_today{purpose}` |

`/status` shows the same numbers as one HTML page. A browser cannot add the header by itself, so open it with a
header extension or a local proxy that adds it.

The ingestion, latency and LLM numbers come from Postgres, so every API process reports the same values. The request
counts are kept in memory per process, starting when the process starts. "Today" for LLM use is the quota day in
`llm.rpd_reset_timezone`. Budgets are the active mode's purpose budgets, capped by the model's daily limit after the
safety margin, which is the cap that `QuotaManager` applies.

Labels only come from fixed sets or from operator config: the source kind and board token, the stage names the code
writes, LLM purposes and statuses. Every label value must be a short token (`[A-Za-z0-9_.:-]`, up to 64 characters),
and anything else is reported as `other`. No query text, chat text or profile value is read to build these views.

## MCP server

`jobmatch.mcp_server` is a [Model Context Protocol](https://modelcontextprotocol.io) server with two read-only tools.

| Tool | Arguments | Returns |
|---|---|---|
| `search_jobs` | `query` (required), `filters` (the API's filter object), `k` (capped at `agent.search_max_k`) | Jobs with id, title, company, location, salary, posted date, apply URL and a short snippet |
| `get_job` | `id` | One job's stored fields and the start of its text (`agent.job_text_chars`) |

The tools run the same code as the chat agent's tools, so they go through `search/service.py` and never call an
LLM. Each call runs on a database connection set to read only, so a tool cannot write even by mistake, and no
search is logged. Posting text is third-party input: titles, companies, locations and text come back inside
`<<<POSTING_DATA>>>` delimiters, and the server's instructions tell the client to treat them as data.

The server runs over stdio and reads postings from the database in `DATABASE_URL`. A read-only database role is a
good idea. Logs go to stderr because stdout carries the protocol.

```bash
DATABASE_URL=postgresql://jobmatch_ro:...@localhost:5432/jobmatch uv run python -m jobmatch.mcp_server
```

### Adding it to a client

Claude Code:

```bash
claude mcp add jobmatch --env DATABASE_URL=postgresql://jobmatch_ro:...@localhost:5432/jobmatch \
  -- uv --directory /path/to/job-match-engine run python -m jobmatch.mcp_server
```

Claude Desktop and other clients that read an `mcpServers` JSON file:

```json
{
  "mcpServers": {
    "jobmatch": {
      "command": "uv",
      "args": ["--directory", "/path/to/job-match-engine", "run", "python", "-m", "jobmatch.mcp_server"],
      "env": {"DATABASE_URL": "postgresql://jobmatch_ro:...@localhost:5432/jobmatch"}
    }
  }
}
```

With the Docker Compose setup, run the server inside the API container instead:
`docker compose exec -T api python -m jobmatch.mcp_server` as the command.

The vector side of search loads the ONNX embedding model from `models/`. Without it, search falls back to full-text
search and says so in `degraded`, as the API does.
