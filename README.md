<!--
README template. Rules:
- Every number comes from a file in eval/results/ or bench/results/. Leave TBD until then.
- Keep the first screen to: one sentence, live link, GIF, results table.
- Delete these comments before publishing.
-->

# Job matching engine

Finds jobs that fit a person, from postings refreshed daily, and measures how well it does.

**[Live demo](TBD)** · [API docs](TBD) · [Eval design](docs/EVAL.md) · [What broke](docs/WHAT_BROKE.md)

![Demo: search, save, then refine with the assistant](docs/demo.gif)
<!-- 20-30 s. Type a search, open one job's reasons, dismiss one, ask the assistant to narrow it down, show the cited jobs. -->

## Results

TBD test queries, graded 0-3 by hand, on a frozen set of TBD postings. Ranges are 95% paired-bootstrap intervals.

| System | nDCG@10 | Change from the row above | MRR@10 | Recall@100* | p95 latency |
|---|---|---|---|---|---|
| Postgres full-text | TBD | | TBD | TBD | TBD |
| BM25 | TBD | TBD | TBD | TBD | offline |
| Vector (bge-small) | TBD | TBD | TBD | TBD | TBD |
| Hybrid (RRF) | TBD | TBD | TBD | TBD | TBD |
| **Hybrid + cross-encoder** | TBD | TBD | TBD | TBD | TBD |
| + profile features | TBD | TBD | TBD | TBD | TBD |

\* Of postings judged relevant. Results file: TBD. The test split has been run TBD times.

**What this shows:** TBD <!-- Two sentences. Name the step that helped most, and one that did not help. -->

**What it does not show:** TBD <!-- One labeller, my idea of relevance, TBD queries, so differences under about TBD can't be detected. -->

### LLM extraction

| Field | Rules F1 | LLM F1 | LLM, 8 per request | Invented values |
|---|---|---|---|---|
| Skills | TBD | TBD | TBD | TBD |
| Seniority | TBD | TBD | TBD | TBD |
| Remote type | TBD | TBD | TBD | TBD |
| Who can apply | TBD | TBD | TBD | TBD |
| Salary | TBD | TBD | TBD | TBD |

Effect on retrieval for queries with hard constraints: TBD.

### Agent

| Metric, 40 scenarios x 3 runs | Result |
|---|---|
| Right tool and arguments | TBD |
| Success on all 3 runs | TBD |
| Cited jobs are real (before / after repair) | TBD / TBD |
| Unsupported claims | TBD |
| Injected postings that changed the output (of 10) | TBD |
| Judge against my labels (true positive / true negative) | TBD / TBD |

### Scale

| | Live service | Local benchmark (100,000 postings) |
|---|---|---|
| Postings | TBD real | TBD real, TBD synthetic |
| First-stage search p50 / p95 | TBD | TBD |
| Database size / HNSW index size | TBD | TBD |
| HNSW recall@100 against exact search | TBD | TBD |

Extrapolated, not measured: TBD <!-- What would change at 1M+ postings, and why you think so. -->

## How it works

```mermaid
flowchart LR
  A[Company job boards<br/>daily] --> B[(Postgres + pgvector)]
  B --> C[Full-text] & D[Vectors]
  C & D --> E[RRF fusion] --> F[Cross-encoder] --> G[Ranked jobs with reasons]
  H[Assistant with tools] -- search_jobs --> C & D
```

- **No LLM in search.** It extracts fields at ingestion and runs the assistant. If it is down or out of quota, search still works.
- **Only changed postings are reprocessed.** A failed or partial fetch never expires jobs.
- **Resumes stay local.** They are parsed on the server, in memory, and discarded.
- **Answers are checked in code.** Every job the assistant cites must have come from a tool call.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the reasons in [docs/DECISIONS.md](docs/DECISIONS.md).

## What broke and how I fixed it

<!-- The best three from docs/WHAT_BROKE.md: symptom with a number, cause, fix, what prevents it now. Only things that really happened. -->

1. TBD
2. TBD
3. TBD

## The eval can fail the build

`make eval` runs the table above on the dev queries, with no LLM and no API key. A pull request that lowers nDCG@10 by more than 0.02 fails. [Here is one that did](TBD).

## Run it

```bash
cp .env.example .env          # set POSTGRES_PASSWORD; GEMINI_API_KEY is optional
docker compose up -d --build
docker compose exec api python -m jobmatch.cli ingest
# open http://localhost:8000
```

| Command | Does |
|---|---|
| `make check` | Lint, types, tests |
| `make eval` | Retrieval eval on dev queries |
| `make eval-llm` | Extraction, agent and judge evals (uses free quota) |
| `make bench` | 100k-posting benchmark |

The operator's `/metrics` and `/status` pages, and an MCP server that lets an assistant search the postings, are described in [docs/MCP.md](docs/MCP.md).

The frozen corpus holds other companies' text, so it is not published. Queries, labels and posting ids are in [eval/](eval/), and `make eval-smoke` runs on made-up postings.

## Real use

TBD people, TBD searches, TBD saves between TBD and TBD. What I changed because of them: TBD.

## Limits

- Relevance labels come from one person. Agreement with myself after 10+ days: kappa TBD.
- Coverage is the TBD companies I listed, not the whole market.
- TBD users is not a fairness evaluation.
- TBD

## Cost

$0 a month: TBD host, Gemini free tier, GitHub Actions. On paid pricing, the LLM use would cost about $TBD a month.

## Data and privacy

Postings come from public Greenhouse, Ashby and Lever job-board APIs, refreshed once a day and linked to the original. See [docs/SOURCES.md](docs/SOURCES.md) and [docs/PRIVACY.md](docs/PRIVACY.md). To have a company removed: TBD contact.
