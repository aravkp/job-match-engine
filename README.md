# Job Sieve

Describe the job you want and get recent openings from company career pages, ranked by how well they fit, with the reasons shown.

**[Live site](https://jobsieve.duckdns.org)** · [API docs](https://jobsieve.duckdns.org/docs) · [Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) · [What broke](docs/WHAT_BROKE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/search-dark.png">
  <img src="docs/images/search.png" alt="Search results for 'python backend engineer' with India only switched on: each card shows title, company, location, salary, matching skills and an Apply button">
</picture>

*The screenshot uses made-up postings, as the banner in it says. The live site has real ones.*

## What it does

- **Searches by meaning and by keyword.** Both run on every search, and a small ranking model orders the best candidates.
- **Shows why each job matched**, and says "not stated" when a posting leaves something out, instead of guessing.
- **Only shows recent jobs.** Anything older than 30 days, or with no date, is dropped.
- **Has an "India only" switch**, plus filters for workplace, seniority, city, salary and where you can apply from.
- **Recommends jobs** from a saved profile and from the jobs you save or dismiss.
- **Needs no account to search**, and does not store those searches. An account adds saved jobs, recommendations and chat; it is a random key, with no email or name. A resume can pre-fill your profile; it is read in memory and discarded.
- **Works on a phone, in dark mode and with JavaScript off.**

There is also an optional chat assistant built on Gemini's free tier. It finds and compares jobs, and links every job it mentions. It has a daily limit, and falls back to plain search results when that runs out.

## Results

**Search quality is not measured yet.** The code to measure it is finished: it compares full-text search, BM25, vectors, both combined, and the ranking model on the same queries, with confidence intervals. It needs relevance grades given by hand, and those are not done. There are no quality claims here until they are.

| System | nDCG@10 | Recall@100 |
|---|---|---|
| Postgres full-text | TBD | TBD |
| BM25 | TBD | TBD |
| Vectors | TBD | TBD |
| Full-text + vectors | TBD | TBD |
| Full-text + vectors + ranking model | TBD | TBD |

The design is in [docs/EVAL.md](docs/EVAL.md) and the grading guide in [docs/LABELLING.md](docs/LABELLING.md).

## Speed and size, on made-up data

Measured on a laptop with 10,000 made-up postings, so this shows how the design behaves. It is not a result about the live site. Source: [latency-2026-12-21.md](bench/results/latency-2026-12-21.md).

| | Measured |
|---|---|
| Finding candidates, before the ranking model, p50 / p95 | 39.55 ms / 46.88 ms |
| Database size | 113.64 MiB |
| Vector index recall@100 against exact search, mean / worst query | 0.8540 / 0.1600 |

The worst query matters: on random clustered vectors, the approximate index can miss most of the right answers for some searches.

On the live site, a search takes a few seconds. Nearly all of that is the ranking model running on a small two-core server. [Measurements on that server](docs/measurements/rerank_sweep-2026-12-23.md) set how many jobs it ranks.

## How it works

```mermaid
flowchart LR
  A[Job sources<br/>once a day] --> B[(Postgres + pgvector)]
  B --> C[Full-text] & D[Vectors]
  C & D --> E[Rank fusion] --> F[Ranking model] --> G[Jobs with reasons]
  H[Assistant with tools] -- search_jobs --> C & D
```

- **No LLM in search or recommendations.** Both work with no API key.
- **Only new or changed postings are processed.** A failed or short fetch never removes jobs.
- **Every job the assistant cites** must have come from one of its tool calls, and code checks that.
- **If the ranking model runs out of time**, the search still returns results and says the order is rougher.

Built with Python 3.12, FastAPI, Postgres 17 with pgvector, ONNX Runtime (`bge-small-en-v1.5` and `ms-marco-MiniLM-L6-v2`), HTMX and Docker Compose. It runs on one AWS `t4g.small` server.

## What broke and how I fixed it

Three of the entries in [docs/WHAT_BROKE.md](docs/WHAT_BROKE.md):

1. **A benchmark reported perfect recall because it compared exact search with itself.** Postgres had quietly ignored the vector index on a small table. The benchmark now forces the index, checks every query plan, and stops if the index was not used.
2. **One bad character could stop the whole job queue.** An error message containing a NUL byte could not be saved, so the worker crashed, retried the same job and never reached the ones behind it. Error text is now cleaned, and a job that keeps failing is set aside.
3. **Different jobs at one company looked like duplicates.** Companies reuse the same long description, so "Backend Engineer" and "Frontend Engineer" passed both similarity checks. Titles must now match too.

## Where the jobs come from

Public job-board APIs from Greenhouse, Ashby, Lever, SmartRecruiters and Recruitee, for a list of companies picked by hand, plus [Jobicy](https://jobicy.com) and Hacker News "Who is hiring". Each source is fetched once a day, and every job links to the original posting. LinkedIn, Indeed and Naukri are not used. Rules and terms for each source are in [docs/SOURCES.md](docs/SOURCES.md).

To have a company's jobs removed, [open an issue](https://github.com/aravkp/job-match-engine/issues).

## Run it

```bash
cp .env.example .env                                # set POSTGRES_PASSWORD; GEMINI_API_KEY is optional
cp config/boards.example.yaml config/boards.yaml    # replace the example companies with your own
docker compose up -d --build
docker compose exec api python -m jobmatch.cli ingest
# open http://localhost:8000
```

| Command | Does |
|---|---|
| `make check` | Lint, types and tests |
| `make eval-smoke` | The search-quality evaluation on made-up postings, with no API key |
| `make eval` | The same on the real queries, once they are graded |
| `make bench` | The scale benchmark |

Every push runs the tests and the evaluation on made-up postings. A change that lowers the ranking score by more than the allowed amount fails the build. It has already blocked one: ranking fewer jobs per search was faster, but failed the check, so it was dropped ([decision 62](docs/DECISIONS.md)).

Deployment is described in [docs/DEPLOY.md](docs/DEPLOY.md), and the MCP server, `/metrics` and `/status` in [docs/MCP.md](docs/MCP.md).

## Limits

- Search quality is unmeasured, as above.
- It covers the companies on the list, not the whole market.
- Location, seniority and salary are read by rules, which miss unusual wording. "India only" therefore hides a few jobs that are in India.
- There is one small server. The database is backed up daily, encrypted, and nothing takes over if the server fails.

## Cost

About $21 a month on AWS, paid from sign-up credits for now. Everything else it uses is free. Details are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Privacy

No name or email is asked for. You can download or delete everything stored about you from the profile page. Search, chat and profile text are never written to the logs. More in [docs/PRIVACY.md](docs/PRIVACY.md).
