# Deployment and free-tier limits

Provider limits change often. Checked 15 December 2026; re-check before relying on them.

## Plan

| | Primary | Fallback |
|---|---|---|
| App and worker | Oracle Cloud Always Free, Ampere A1 (ARM64) | Render free web service; ingestion in GitHub Actions |
| Database | Postgres in the same compose file | Neon Free |
| Models | fp32 ONNX | int8 ONNX, to fit 512 MB |
| Cost | $0 | $0 |

Try Oracle for up to 3 days in Phase 2. If there is no capacity or the account fails, use the fallback and move on.

## Limits that matter

| Provider | Limit | Effect on the design |
|---|---|---|
| [Oracle A1](https://docs.oracle.com/en-us/iaas/Content/FreeTier/resourceref.htm) | **2 OCPU and 12 GB in total**, halved in June 2026. Many pages, including some of Oracle's own, still say 4 and 24 | Create one VM of exactly 2 OCPU / 12 GB, even during the trial. If a free tenancy is over the limit, **all** its A1 instances are disabled, then deleted after 30 days |
| | Idle VMs may be reclaimed when 7-day CPU, network and memory use are all under 20% | Real ingestion and loaded models help. Monitor, and keep off-machine backups |
| [Neon Free](https://neon.com/faqs/free-plan-limits-and-quotas) | 1 GB storage and 5 GB transfer per project, 100 compute hours a month, sleeps after 5 minutes | Writes fail at 1 GB. Keep to 40k postings or fewer. Do not poll the queue from an always-on process, or the hours run out |
| [Render free](https://render.com/articles/do-render-apps-sleep-or-have-cold-starts) | 512 MB RAM, sleeps after 15 minutes, about 1 minute to wake | int8 models only. Say "first load takes a minute" on the page |
| Render free Postgres | Deleted after 30 days | Do not use |
| Supabase Free | 500 MB, pauses after a week without activity | Too tight for 30k postings with growth |
| Hugging Face Docker Spaces | Reported to need a paid plan now | Not a $0 option |
| GitHub Actions schedules | Can be late or dropped. Disabled after 60 days without repo activity | Fine for evals. For ingestion, catch up on the next run and alert on age |

Card requirements were not verified for Oracle; expect to need one at sign-up.

## Storage, measured

100,000 synthetic postings (average 3,570 characters) on PostgreSQL 16, pgvector 1.0.0, with the schema in `db/schema.sql`:

| Part | Size |
|---|---|
| Posting text, full-text column, other columns | 820 MB |
| Full-text and skills GIN indexes | 72 MB |
| `halfvec(384)` table and its key | 90 MB |
| HNSW index (m=16) | 112 MB |
| **Whole database** | **1,106 MB, about 11 KB per posting** |

So about 220 MB for 20k postings and 330 MB for 30k. The stored full-text column is larger than the text itself. If space runs out, drop the stored `fts` column first and index the expression instead, at the cost of slower ranking. Real postings will differ; measure again in Phase 1.

## Memory (estimates, measure on the host)

| Part | Approximate RAM |
|---|---|
| bge-small + MiniLM-L6, fp32 ONNX | 220 MB |
| The same, int8 | 60 MB |
| Python, FastAPI, ONNX Runtime | 200-300 MB |
| PyTorch, if it were installed | +300-500 MB |

On Render, the int8 version should fit and fp32 probably will not. On Oracle there is plenty: give Postgres 3 GB of `shared_buffers`.

## LLM throughput

At 500 requests a day (unconfirmed), keeping 350 for extraction and 8 postings per request, that is 2,800 postings a day. A 20k backfill takes about a week, so start it early in Phase 5. In normal running, 100 requests cover 800 new or changed postings, which leaves about 300 for the agent, or roughly 100 chat turns a day.

## Server checklist

- Pick the home region with care; it cannot be changed later. Build images for `linux/arm64` and `linux/amd64`.
- Open only ports 80, 443 and SSH, in **both** the Oracle security list and the VM firewall. Key-only SSH.
- Free HTTPS needs a hostname; a free dynamic DNS name works.
- `PG_SHARED_BUFFERS=3GB` in `.env`. Set log rotation for Docker.
- Nightly `pg_dump`, encrypted, to object storage outside the VM. It contains user data, so never store it on GitHub. Test a restore in Phase 8.
- External uptime check on `/readyz`.

## If you can spend a little

1. **About $5 of Gemini credit, first.** It moves the project to the paid data terms, which removes the privacy limits above, and raises the request limits. At $0.30 and $2.50 per million input and output tokens, with about 1,200 in and 300 out per posting, $5 covers about 4,500 postings (estimate; confirm current prices). Set a hard budget cap.
2. Neon's pay-as-you-go plan: $0.106 per compute hour and $0.35 per GB-month, with no minimum.
