# Deployment and free-tier limits

Provider limits change often. Checked 15 December 2026, AWS rows 23 December 2026; re-check before relying on them.

## Plan

| | Primary | Fallback |
|---|---|---|
| App and worker | AWS EC2 `t4g.small` (2 vCPU Graviton, 2 GB, ARM64), Sydney, Free plan | Render free web service; ingestion in GitHub Actions |
| Database | Postgres in the same compose file | Neon Free |
| Models | fp32 ONNX | int8 ONNX, to fit 512 MB |
| Cost | About $21 a month, paid from Free plan credits ($101.59 left on 2026-12-23, plan ends 2027-06-05); then a paid plan or a move | $0 |

Oracle was the first plan; the author chose AWS instead on 2026-12-23 (`docs/DECISIONS.md` #59). If the AWS account fails, use the fallback and move on.

## Limits that matter

| Provider | Limit | Effect on the design |
|---|---|---|
| [AWS Free plan](https://aws.amazon.com/free/free-tier-faqs/) | $100 credit at sign-up, up to $100 more for set tasks. Ends when the credits run out **or after 6 months**, whichever is first. The account is deleted 90 days later unless upgraded to a paid plan | At $21 a month the remaining credits last until about mid-May 2027; the budget and EC2 launch tasks ($20 each) would cover the rest. Calendar reminder for 1 May 2027: upgrade or move. Keep backups outside AWS (R2) |
| EC2 `t4g.small`, Sydney | $0.0212 an hour (AWS Price List API, 2026-12-23), so about $15.50 a month. Plus about $3.60 for the public IPv4 address and about $2 for 20 GB of gp3 disk | 2 GB RAM is tight: small Postgres cache, swap file, measure on the host. Credit specification Standard, so CPU bursts never bill extra |
| Oracle A1 (not used) | 2 OCPU / 12 GB, free indefinitely, but capacity and sign-up uncertain | Revisit if the AWS bill after the Free plan is unwelcome |
| [Neon Free](https://neon.com/faqs/free-plan-limits-and-quotas) | 1 GB storage and 5 GB transfer per project, 100 compute hours a month, sleeps after 5 minutes | Writes fail at 1 GB. Keep to 40k postings or fewer. Do not poll the queue from an always-on process, or the hours run out |
| [Render free](https://render.com/articles/do-render-apps-sleep-or-have-cold-starts) | 512 MB RAM, sleeps after 15 minutes, about 1 minute to wake | int8 models only. Say "first load takes a minute" on the page |
| Render free Postgres | Deleted after 30 days | Do not use |
| Supabase Free | 500 MB, pauses after a week without activity | Too tight for 30k postings with growth |
| Hugging Face Docker Spaces | Reported to need a paid plan now | Not a $0 option |
| GitHub Actions schedules | Can be late or dropped. Disabled after 60 days without repo activity | Fine for evals. For ingestion, catch up on the next run and alert on age |

AWS asks for a card at sign-up; the Free plan does not charge it unless you upgrade.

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

On Render, the int8 version should fit and fp32 probably will not.

On the 2 GB `t4g.small`, a rough budget with fp32 models: `api` with both models 0.5 GB, `worker` with the embedder 0.4 GB, Postgres with 256 MB `shared_buffers` 0.4 GB, Caddy and the OS 0.4 GB. About 1.7 GB, plus a 2 GB swap file for spikes. These are estimates: measure with `free -m` and `docker stats` after the first ingest. If it swaps under normal load, int8 weights are the next step, with their own decision entry and an eval re-run, because they change the vectors.

## LLM throughput

At 500 requests a day (unconfirmed), keeping 350 for extraction and 8 postings per request, that is 2,800 postings a day. A 20k backfill takes about a week, so start it early in Phase 5. In normal running, 100 requests cover 800 new or changed postings, which leaves about 300 for the agent, or roughly 100 chat turns a day.

## Server checklist

- Region `ap-southeast-2` (Sydney): an organization policy on the account denies EC2 in Mumbai. Build the image on the server (native `linux/arm64`); the multi-arch build is only for the Render fallback.
- Open only ports 80 and 443 in the security group. No SSH: administer through SSM Session Manager and Run Command. IMDSv2 only, Elastic IP.
- 2 GB swap file. Credit specification Standard. A $30 monthly budget alert that ignores credits.
- Free HTTPS needs a hostname; a free dynamic DNS name works.
- `PG_SHARED_BUFFERS=256MB` and `PG_MAINTENANCE_WORK_MEM=128MB` in `.env`. Set log rotation for Docker.
- Nightly `pg_dump`, encrypted, to object storage outside the VM. It contains user data, so never store it on GitHub. Test a restore in Phase 8.
- External uptime check on `/readyz`.

## Updating the server

Run as root in the checkout, through SSM:

```bash
cd /home/ubuntu/job-match-engine
sudo -u ubuntu git fetch -q origin && sudo -u ubuntu git show origin/main:scripts/deploy.sh > /root/deploy.sh && bash /root/deploy.sh
```

It builds `origin/main`, waits for `/readyz`, then deletes older rollback images and the build cache, keeping the version that was live before as `rollback-<commit>`. If the new version is not ready in 90 seconds, it puts the old one back.

## Daily backups

`jobmatch-backup.timer` runs `scripts/nightly_backup.sh` at 02:30 UTC. It encrypts a dump with a public certificate and adds it to a private S3 bucket under `nightly/`, where a lifecycle rule deletes it after 30 days. The instance role may only add new objects there: not read, replace or delete. The private key is kept off the server.

To set it up on a new server, as root: put the public certificate in `/root/.jobmatch-backup-cert.pem`, put `BACKUP_BUCKET`, `BACKUP_REGION` and `BACKUP_CERT_FILE` in `/root/.jobmatch-backup.env`, then run `scripts/install_backup_timer.sh`.

- Run one now: `systemctl start jobmatch-backup.service`
- See the last result: `journalctl -u jobmatch-backup.service -n 20`

A failed run is retried up to three times, 15 minutes apart. If no complete backup reaches the bucket for 27 hours, the CloudWatch alarm `jobsieve-backup-missing` sends an email through the SNS topic `jobsieve-alerts`. It counts matches of the EventBridge rule `jobsieve-backup-arrived` on the bucket, so it also works when the server is down. These three were made in the AWS account by hand, not by a script here.

## If you can spend a little

1. **About $5 of Gemini credit, first.** It moves the project to the paid data terms, which removes the privacy limits above, and raises the request limits. At $0.30 and $2.50 per million input and output tokens, with about 1,200 in and 300 out per posting, $5 covers about 4,500 postings (estimate; confirm current prices). Set a hard budget cap.
2. Neon's pay-as-you-go plan: $0.106 per compute hour and $0.35 per GB-month, with no minimum.
