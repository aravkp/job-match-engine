# Release queue

Finished work that a person has to switch on. Nothing here is applied automatically. Each step gives what it is, the
exact command or click-path, the risk and the rollback. Sessions add steps at the end, saying where each belongs in
the order. T31 tidies everything into one ordered list.

## Facts every step relies on

- All code for this project lives in this repo: app, worker, migrations, Dockerfile, Caddyfile, CI workflows, backup
  and deploy scripts. There is no other place to change them.
- Before changing anything that is deployed (the server's `.env`, Caddy, compose, cron, backups), read what is running
  there first and compare it with this repo.
- The repo is public. Keys, `.env`, the eval corpus, backups and posting text never go into it.
- Runs had no Gemini key and no real database. Everything LLM-side was tested only against the fake model.

---

## Phase 0 (T02): Database migrations, Docker clean-clone check, and GitHub CI

Order: run step 1 locally after reviewing Phase 0, and check step 2 after the branch is pushed to GitHub.

### 1. Clean-clone local Docker database check (Phase 0 exit check)
- **What:** Verify `docker compose up -d db && make migrate test` against the `pgvector/pgvector:1.0.0-pg17` container (Docker is not available in the unattended build environment).
- **Exact command:**
  ```sh
  # From a clean clone with .env containing POSTGRES_PASSWORD and DATABASE_URL:
  docker compose up -d db && make migrate test
  ```
- **Risk:** Low. Runs only locally against Docker's Postgres volume; catches any Postgres 17 / pgvector 1.0 differences from local Postgres 18.3 / pgvector 0.8.1.
- **Rollback:** `docker compose down -v` removes the local container and volume.

### 2. Confirm the first CI run on GitHub is green (and check Action major versions)
- **What:** Confirm the first CI run on GitHub is green for `.github/workflows/ci.yml` (`uv sync --locked`, `make migrate`, `make check` against `pgvector/pgvector:1.0.0-pg17`), and confirm `actions/checkout@v4` and `astral-sh/setup-uv@v5` are the desired pinned major versions (Context7 was unavailable in the unattended run to check latest Action majors).
- **Exact click-path:** Open the repository on GitHub -> **Actions** tab -> **CI** workflow -> inspect the latest run for `autopilot/build` (or PR) and confirm all steps pass green.
- **Risk:** Low. If an Action major tag is deprecated or fails on `ubuntu-latest`, CI fails safely before any merge.
- **Rollback:** Update the `uses:` major tag in `.github/workflows/ci.yml` or revert the commit on `autopilot/build`.

---

## Phase 0 (T03): AI Studio limits and Phase 0 probe scripts

Order: complete steps 1-4 locally with your own `GEMINI_API_KEY` and one public board token per ATS before merging Phase 0 into `main`.

### 1. Record real AI Studio rate limits and read date in `config/limits.yaml`
- **What:** Replace the unconfirmed placeholder limits (`rpm`, `rpd`, `input_tpm`) under `llm.models.gemini-3.5-flash-lite` in `config/limits.yaml` with the real values shown in your Google AI Studio project, and set `checked_on` to today's date (`YYYY-MM-DD`). Also add the chosen `llm.judge_model` (and its entry under `llm.models`) once step 2 confirms a reliable judge model.
- **Exact click-path / file:**
  1. Open **Google AI Studio** -> select your free-tier project (no billing account) -> **API keys / Rate limits** and read RPM, RPD, and input TPM for `gemini-3.5-flash-lite`.
  2. Edit [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) under `llm.models.gemini-3.5-flash-lite` (`rpm`, `rpd`, `input_tpm`, `checked_on`).
- **Risk:** Low. If limits are lower than the placeholders (`15` RPM / `500` RPD), running without updating them can hit 429 quota errors once LLM tasks start in Phase 5+.
- **Rollback:** `git checkout -- config/limits.yaml`.

### 2. Run the four Gemini / Judge probe scripts
- **What:** Run probes 1-4 from `scripts/probes/` with `GEMINI_API_KEY` exported in your shell (free-tier project key). Note: `judge_json.py` requires either `llm.judge_model` set in `config/limits.yaml` (along with its `llm.models` entry) or `--model <candidate-judge-model>` on the command line (pass `--delay 4.5` if your RPM is ~15 so 20 calls stay under RPM).
- **Exact commands:**
  ```sh
  export GEMINI_API_KEY="your-key-here"
  uv run python scripts/probes/function_calling.py
  uv run python scripts/probes/json_schema.py
  uv run python scripts/probes/tools_and_schema.py
  uv run python scripts/probes/judge_json.py --model <gemma-4-model-id> --delay 4.5
  ```
- **Risk:** Minimal free-tier quota usage (1 request for `json_schema`, 1-2 for `tools_and_schema`, 2 for `function_calling`, 20 for `judge_json` — 24-25 requests total). No private or user data is sent.
- **Rollback:** No repository state is modified by running the probes; if `tools_and_schema` fails, keep Decision 3 (`final_answer` as a tool) unchanged. If the hosted judge fails 20/20 JSON, switch `judge_model` to a small local Ollama model and record why in `docs/DECISIONS.md`.

### 3. Run the Ashby and Greenhouse board probes
- **What:** Run probes 5-6 against one public board token each from companies you plan to list in `config/boards.yaml`. The scripts print only field names and counts, never posting text.
- **Exact commands:**
  ```sh
  uv run python scripts/probes/ashby_id.py <ashby-board-token>
  uv run python scripts/probes/greenhouse_first_published.py <greenhouse-board-token>
  ```
- **Risk:** Sends 1 polite `GET` request per script to public ATS endpoints with `User-Agent` pointing to the repo URL.
- **Rollback:** Read-only requests; no local state changed.

### 4. Paste probe results into `docs/DECISIONS.md`
- **What:** Each probe prints a summary line followed by a formatted Markdown table row (`| <Probe> | <Result> | <YYYY-MM-DD> |`). Paste each printed row into the `## Phase 0 probe results` table in [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md) (replacing the corresponding `TBD` row), and update Decision 1 / Decision 3 / `config/limits.yaml` if a probe changes them.
- **Exact location:** [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md) under `## Phase 0 probe results`.
- **Risk:** Low (documentation-only update).
- **Rollback:** `git checkout -- docs/DECISIONS.md`.

---

## Phase 1 (T11): Real board list, `boards check`, first ingest, eyeball check, and 50-pair dedup check

Order: complete steps 1–6 locally against your Postgres database after Phase 0 is complete and before freezing any eval corpus. Note: `config/boards.yaml` and `eval/labels/dedup_pairs.csv` contain your curated board list / hand labels (keep `config/boards.yaml` untracked or verify `.gitignore`; never commit posting text).

### 1. Fill `config/boards.yaml` (150–300 boards, India hirers marked)
- **What:** Copy [config/boards.example.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/boards.example.yaml) to `config/boards.yaml` and populate it by hand from career pages you would actually apply to (targeting at least 100–300 boards and ~15k–30k active postings across `greenhouse`, `ashby`, and `lever`, marking `hires_in_india: true` where applicable). Remove or comment out the `hn:` section until Phase 5 (T22 adds the Hacker News adapter; until then `boards check` reports `hn` as `ERROR` with `No adapter registered for source 'hn'`). Also fill `config/fx.yaml` if you want non-INR salaries converted during extraction.
- **Exact commands / file:**
  ```sh
  cp config/boards.example.yaml config/boards.yaml
  # Edit config/boards.yaml with hand-picked tokens from Greenhouse / Ashby / Lever career URLs
  ```
- **Risk:** Low. `config/boards.yaml` stays local (never enumerate tokens automatically per `docs/SOURCES.md`).
- **Rollback:** `rm -f config/boards.yaml` (or edit out offending board entries).

### 2. Run `jobmatch boards check` to validate every token
- **What:** Probe every enabled board in `config/boards.yaml` once (respecting the 1 s per-host delay and 120 s Ashby timeout) and verify there are no dead tokens (`404`/`410`) or unexpected payload errors before ingesting.
- **Exact command:**
  ```sh
  uv run jobmatch boards check
  ```
- **Risk:** Sends 1 polite `GET` request per board (plus pagination for Lever) with `User-Agent` pointing to the repo URL. Exits non-zero if any board is `dead` or `error`; remove or fix dead tokens in `config/boards.yaml` and re-run until `dead=0 error=0`.
- **Rollback:** Edit or remove failing tokens in `config/boards.yaml`.

### 3. Download ONNX embedding model files (if not already present) and run the first real ingest
- **What:** Ensure `models/bge-small-en-v1.5/` has the SHA-verified ONNX model, ensure `DATABASE_URL` points to your running local Postgres (`make up && make migrate`), run the first real ingest (`make ingest`), and run the worker to drain the queued `extract`, `embed`, and `dedup` jobs.
- **Exact commands:**
  ```sh
  make models
  make ingest
  # Drain extract -> embed -> dedup jobs in a worker process (stop with Ctrl-C / SIGTERM once idle)
  uv run python -m jobmatch.worker
  ```
- **Risk:** Fetches every board once (~150–300 polite HTTP requests spaced by 1 s per host) and inserts postings into your local database. Verify counts reach at least 15k active postings from 100+ boards, and run `make ingest` a second time to confirm `inserted=0 changed=0 expired=0 queued=0`.
- **Rollback:** Truncate/reset local dev tables (`TRUNCATE sources, source_runs, postings, posting_extractions, posting_embeddings, lexeme_df, jobs RESTART IDENTITY CASCADE;`) or `docker compose down -v`.

### 4. Eyeball check 10 random postings per source against their live web pages
- **What:** Sample 10 random active postings from each ingested source (`greenhouse`, `ashby`, `lever`) in Postgres, open each posting's `url` in a browser, and verify by eye that `title`, `company`, `location_raw`, `posted_at`, redacted `description`, `apply_url`, and extracted filter columns (`remote_type`, `countries`, `cities`, `eligible_countries`, `salary_min_inr`/`salary_max_inr`, `skills`) match the live web page without garbled HTML, leaked emails/phones, or systematic extraction errors.
- **Exact SQL query to sample 10 IDs and URLs per source:**
  ```sh
  psql "$DATABASE_URL" -c "
    SELECT kind, id, title, company, location_raw, remote_type, countries, cities, salary_min_inr, url
    FROM (
      SELECT s.kind, p.*, row_number() OVER (PARTITION BY s.kind ORDER BY random()) AS rn
      FROM postings p
      JOIN sources s ON s.id = p.source_id
      WHERE p.status = 'active' AND s.kind IN ('greenhouse', 'ashby', 'lever')
    ) t
    WHERE rn <= 10
    ORDER BY kind, id;
  "
  ```
- **Risk:** Read-only inspection; catches adapter mapping or rules-extraction bugs before search and eval freeze.
- **Rollback:** N/A (read-only). If an adapter bug is found, fix the adapter, update affected postings, and re-run.

### 5. Hand-check 50 candidate duplicate pairs and measure dedup precision
- **What:** Export a deterministic sample of 50 candidate duplicate pairs outside `eval/labels/`, inspect the two URLs/titles/locations by hand, record `posting_id_a,posting_id_b,is_duplicate` (IDs and labels only — never posting text) into [eval/labels/dedup_pairs.csv](file:///Users/aravkapoor/job-match-engine-autopilot/eval/labels/dedup_pairs.csv), and measure precision.
- **Exact commands:**
  ```sh
  uv run jobmatch dedup pairs --sample 50 --out /tmp/dedup_pairs_to_check.csv
  # Inspect /tmp/dedup_pairs_to_check.csv and copy only (posting_id_a, posting_id_b, is_duplicate) to eval/labels/dedup_pairs.csv
  uv run jobmatch dedup precision
  ```
- **Risk:** Low. If precision is too low, raise `dedup.embedding_threshold` (`0.9`) or `dedup.minhash_threshold` (`0.8`) in [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) and record the change in [docs/DECISIONS.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DECISIONS.md).
- **Rollback:** `rm -f eval/labels/dedup_pairs.csv` or revert threshold changes in `config/limits.yaml`.

---

## Phase 2 (T15): Multi-arch image build, Oracle VM provisioning, DNS/HTTPS, first deploy, daily schedule, uptime check, and backup/restore

Order: complete steps 1–6 in order once Phase 1 ingestion is verified locally. If Oracle Always Free A1 capacity is unavailable in your home region after 3 days of trying, use the Render free web service + Neon Free fallback documented in [docs/DEPLOY.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DEPLOY.md) (with int8 ONNX weights).

### 1. Multi-arch container image build (`linux/amd64` and `linux/arm64`)
- **What:** Verify `Dockerfile` builds cleanly for both `linux/amd64` and `linux/arm64` (fetching SHA-256 pinned `bge-small-en-v1.5` weights with `onnxruntime`, zero PyTorch, and non-root `jobmatch` user) and runs `docker compose` locally.
- **Exact commands:**
  ```sh
  # Build multi-arch image locally with Docker Buildx (push to GHCR/registry if deploying prebuilt, or build on the VM)
  docker buildx create --use --name jobmatch-builder || docker buildx use jobmatch-builder
  docker buildx build --platform linux/amd64,linux/arm64 -t jobmatch:phase2 .
  # Local compose smoke check (single-arch native build + /readyz):
  docker compose up -d db
  docker compose run --rm api alembic upgrade head
  docker compose up -d --build api worker
  curl -fsS http://127.0.0.1:8000/healthz
  curl -fsS http://127.0.0.1:8000/readyz
  ```
- **Risk:** Medium. First build downloads Debian slim layers, Python wheels from `uv.lock`, and ~130 MB of ONNX weights from Hugging Face. Ensure `.env` exists locally (copied from `.env.example`) before running `docker compose`.
- **Rollback:** `docker compose down` stops local containers; `docker buildx rm jobmatch-builder` removes the builder instance.

### 2. Provision Oracle Cloud Always Free Ampere A1 VM, firewalls (both places), DNS, and HTTPS prerequisites
- **What:** Provision the Oracle Cloud Always Free VM per [docs/DEPLOY.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DEPLOY.md), configure firewalls in **both** the Oracle VCN Security List and the VM OS firewall, harden SSH, configure Docker log rotation, and point DNS at the VM before starting Caddy.
- **Exact click-path and commands:**
  1. **Home region & tenancy limit (Oracle Cloud Console):** Pick your home region carefully (immutable after creation). Create **one** Ampere A1 (`VM.Standard.A1.Flex`, `linux/arm64`) instance with **exactly 2 OCPU and 12 GB RAM** (the total Always Free A1 cap since June 2026; never exceed 2 OCPU / 12 GB even during free trial, or all A1 instances are disabled and deleted after 30 days). Use key-only SSH (`~/.ssh/id_ed25519.pub`).
  2. **Oracle Cloud firewall (VCN -> Security List / NSG):** Add ingress rules only for TCP `80` (`0.0.0.0/0`), TCP `443` (`0.0.0.0/0`), and TCP `22` (restricted to your own IP CIDR where possible). Never open port `5432`.
  3. **VM OS firewall & SSH hardening (on the VM):**
     **Do not use `ufw` on an Oracle Ubuntu image.** Oracle warns that enabling UFW can stop the instance from booting, because UFW can drop the preinstalled iptables rules the boot volume needs (Oracle Compute known issues: "Ubuntu instance fails to reboot after enabling Uncomplicated Firewall (UFW)"). Oracle's Ubuntu images already run iptables from `/etc/iptables/rules.v4`, which allows SSH and ends `INPUT` with a `REJECT`. Add 80 and 443 there, and leave every other line (link-local, iSCSI, SSH) as it is:
     ```sh
     # Ubuntu (Oracle image). Keep a copy for rollback first:
     sudo cp /etc/iptables/rules.v4 /etc/iptables/rules.v4.bak
     sudo grep -n 'dport 22' /etc/iptables/rules.v4   # the SSH ACCEPT line in the INPUT chain
     sudo nano /etc/iptables/rules.v4
     #   Directly below that SSH line, and above the final "-A INPUT -j REJECT ..." line, add:
     #   -A INPUT -p tcp -m state --state NEW -m tcp --dport 80 -j ACCEPT
     #   -A INPUT -p tcp -m state --state NEW -m tcp --dport 443 -j ACCEPT
     sudo iptables-restore < /etc/iptables/rules.v4
     sudo iptables -L INPUT -n --line-numbers         # 80 and 443 must appear above the REJECT line

     # Oracle Linux instead (firewalld):
     # sudo firewall-cmd --permanent --add-service=http --add-service=https && sudo firewall-cmd --reload

     # Confirm PasswordAuthentication no in /etc/ssh/sshd_config and reload sshd
     ```
     Rollback for this sub-step: `sudo cp /etc/iptables/rules.v4.bak /etc/iptables/rules.v4 && sudo iptables-restore < /etc/iptables/rules.v4`. Keep your current SSH session open until a second SSH login works.
  4. **Docker + log rotation (on the VM):** Install Docker Engine + Compose v2 plugin, and configure `/etc/docker/daemon.json` so container logs never fill the disk:
     ```json
     {
       "log-driver": "json-file",
       "log-opts": { "max-size": "10m", "max-file": "5" }
     }
     ```
     Then `sudo systemctl restart docker`.
  5. **DNS:** Create an `A` record (or free dynamic DNS hostname) pointing `<your-domain>` to the VM's reserved public IPv4 address and wait for propagation (`dig +short <your-domain>`).
- **Risk:** High if misconfigured: exceeding 2 OCPU / 12 GB triggers tenancy-wide A1 termination; opening `5432` or password SSH exposes the host; missing either firewall layer blocks Let's Encrypt HTTP-01/TLS-ALPN-01 challenges on ports `80`/`443`.
- **Rollback:** Terminate the VM / delete the DNS `A` record / remove ingress rules in Oracle Cloud Console if provisioning fails.

### 3. First deploy with HTTPS (`Caddyfile` + `docker-compose.yml` `--profile prod`)
- **What:** Clone the repo on the VM, supply `.env` and `config/boards.yaml` (and `config/fx.yaml`), migrate Postgres, start `db`, `api`, `worker`, and `caddy` (`--profile prod`) for automatic HTTPS, and capture real-data query plans on the live corpus once ingested.
- **Exact commands (on the VM):**
  ```sh
  git clone https://github.com/aravkp/job-match-engine.git && cd job-match-engine
  cp .env.example .env
  # Edit .env:
  #   POSTGRES_PASSWORD=<strong-random-password>
  #   DATABASE_URL=postgresql://jobmatch:<strong-random-password>@127.0.0.1:5432/jobmatch
  #   ADMIN_API_KEY=<long-random-secret>
  #   JOBMATCH_HOSTNAME=<your-domain>
  #   PUBLIC_BASE_URL=https://<your-domain>
  #   PG_SHARED_BUFFERS=3GB
  #   PG_MAINTENANCE_WORK_MEM=512MB
  #   GEMINI_TIER=free
  # Copy your curated config/boards.yaml (and config/fx.yaml) into ./config/
  chmod 600 .env

  docker compose up -d db
  docker compose run --rm api alembic upgrade head
  docker compose --profile prod up -d --build

  # Verify HTTPS, health, and readiness (or source .env first with: set -a && . ./.env && set +a):
  curl -fsS "https://<your-domain>/healthz"
  curl -fsS "https://<your-domain>/readyz"

  # After initial real ingest + worker drain, capture real-data EXPLAIN plans on the server:
  # docker compose exec -T api python bench/explain/capture.py --out-dir /tmp/explain
  # docker compose cp api:/tmp/explain/. bench/explain/
  ```
- **Risk:** Medium. If `JOBMATCH_HOSTNAME` DNS has not propagated yet, Caddy's ACME certificate issuance fails and rate-limits after repeated retries; test `dig +short` first. Never commit `.env` or `config/boards.yaml`.
- **Rollback:** `docker compose --profile prod down` stops all containers cleanly while preserving `pgdata` and `caddy_data` volumes; revert to a previous git commit and re-run `docker compose --profile prod up -d --build` if an image change breaks.

### 4. Verify the daily schedule (`worker`) and three consecutive daily runs
- **What:** Confirm the `worker` container stays up, triggers `ingest.daily_cron_utc` (`17 1 * * *` UTC in [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml)), drains `extract` -> `embed` -> `dedup` jobs, and succeeds for **three consecutive daily runs** (PRD.md Phase 2 exit check). Also keep an eye on Oracle's 7-day <20% utilization idle reclamation rule ([docs/DEPLOY.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DEPLOY.md)).
- **Exact commands:**
  ```sh
  # On the VM: inspect worker logs and recent runs
  docker compose --profile prod ps worker
  docker compose --profile prod logs --tail=100 worker

  # From anywhere (replace <admin-key> and <your-domain> with your values): inspect source_runs status over 3 days
  curl -fsS -H "X-Admin-Key: <admin-key>" "https://<your-domain>/admin/runs?limit=50"
  ```
- **Risk:** Low. `/readyz` only catches a total stop: it flips to `503` when no board at all has had a successful run within `readyz_max_ingest_age_hours` (`48.0` h), for example when `worker` is down. It takes the latest successful run across every source, so one working board keeps it at `200`. A single broken token in `boards.yaml` never shows on `/readyz`; spot failing boards in `/admin/runs` each day.
- **Rollback:** Fix `config/boards.yaml` and run `curl -X POST -H "X-Admin-Key: <admin-key>" "https://<your-domain>/admin/ingest"` (or `docker compose --profile prod restart worker`).

### 5. External uptime check on `/readyz`
- **What:** Configure an external uptime monitor (e.g., UptimeRobot / Better Stack / Healthchecks.io free tier) to probe `GET https://<your-domain>/readyz` every 5 minutes and alert when status != `200` (which checks DB reachability, ONNX embedder integrity, and ingest freshness `<= 48h`).
- **Exact click-path:** In your uptime monitor dashboard -> **Add Monitor** -> HTTP(S) `GET https://<your-domain>/readyz` -> interval `5 min` -> alert on HTTP status `!= 200` (or JSON `"ready":false`).
- **Risk:** Low. Remember `/readyz` returns `200` when `never_run` (`source_runs` empty) so initial deploy passes, then enforces `<= 48h` age after the first run.
- **Rollback:** Pause or delete the monitor in the uptime service UI.

### 6. Off-machine encrypted backup target, nightly schedule, and first restore drill
- **What:** Provision S3-compatible off-machine object storage (e.g., Cloudflare R2 free tier, Backblaze B2, or OCI Object Storage S3-compatible bucket — never GitHub, since backups can contain user keys/profiles), set `BACKUP_STORAGE_URI`, `BACKUP_ENCRYPTION_KEY`, and S3 credentials on the VM, schedule nightly `scripts/backup.sh`, and run a **first restore drill** with `scripts/restore.sh` into a throwaway Postgres database/container.
- **Exact commands (on the VM):**
  Run every command in this step in a root shell, because `/root/.jobmatch-backup.env` is readable only by root (as the `ubuntu` user, `. /root/...` is denied):
  ```sh
  sudo -i
  cd /home/ubuntu/job-match-engine   # wherever you cloned the repo in step 3
  # 1. Install awscli + postgresql-client-17 on the VM (matching pgvector/pgvector:1.0.0-pg17;
  #    add the PostgreSQL PGDG apt repo on Ubuntu/Debian if postgresql-client-17 is not in the default repo)
  # 2. Add backup environment variables to /root/.jobmatch-backup.env (chmod 600):
  #    DATABASE_URL=postgresql://jobmatch:<POSTGRES_PASSWORD>@127.0.0.1:5432/jobmatch
  #    BACKUP_STORAGE_URI=s3://<bucket-name>/jobmatch-backups
  #    AWS_ENDPOINT_URL=<s3-compatible-endpoint-if-not-aws>
  #    AWS_ACCESS_KEY_ID=<key-id>
  #    AWS_SECRET_ACCESS_KEY=<secret>
  #    BACKUP_ENCRYPTION_KEY=<long-random-passphrase-stored-in-password-manager>

  # 3. Run first manual backup and inspect the uploaded .dump.enc + .sha256:
  set -a && . /root/.jobmatch-backup.env && set +a
  ./scripts/backup.sh

  # 4. First restore drill into a throwaway Postgres container (verify counts and a full-text search):
  docker run -d --name jm-restore-drill -e POSTGRES_PASSWORD=drill -p 127.0.0.1:55432:5432 pgvector/pgvector:1.0.0-pg17
  until pg_isready -h 127.0.0.1 -p 55432 -U postgres; do sleep 1; done
  psql "postgresql://postgres:drill@127.0.0.1:55432/postgres" -c "CREATE DATABASE jobmatch;"
  TARGET_DATABASE_URL="postgresql://postgres:drill@127.0.0.1:55432/jobmatch" ./scripts/restore.sh
  CHECK="SELECT (SELECT count(*) FROM postings) AS postings, (SELECT count(*) FROM posting_embeddings) AS embeddings, (SELECT count(*) FROM postings WHERE fts @@ to_tsquery('english', 'python')) AS fts_python;"
  psql "$DATABASE_URL" -c "$CHECK"                                              # source (live) database
  psql "postgresql://postgres:drill@127.0.0.1:55432/jobmatch" -c "$CHECK"       # restored copy: all three must match
  # (if the nightly ingest ran between backup and check, re-run backup.sh and restore again before comparing)
  docker rm -f jm-restore-drill

  # 5. Add nightly cron (e.g., 02:30 UTC, after the 01:17 UTC ingest) in /etc/cron.d/jobmatch-backup:
  #    Include /usr/local/bin and /snap/bin in PATH so aws CLI is found under cron:
  # PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin
  # 30 2 * * * root set -a && . /root/.jobmatch-backup.env && set +a && /path/to/job-match-engine/scripts/backup.sh >> /var/log/jobmatch-backup.log 2>&1
  ```
- **Risk:** High if the encryption key is lost or `pg_dump` major version does not match Postgres 17: an untested backup is not a backup, and losing `BACKUP_ENCRYPTION_KEY` makes every archive unrecoverable. Store `BACKUP_ENCRYPTION_KEY` in a password manager off the VM.
- **Rollback:** `docker rm -f jm-restore-drill` cleans up the drill container; remove the cron line and delete test objects from the bucket if aborting.

---

## Phase 3 (T16): Eval v0 queries, frozen corpus snapshot, and blind pooling

Order: follow `docs/EVAL.md` strictly (1. write queries -> 2. freeze snapshot -> 3. build pools -> 4. label blind). Never look at search results before writing `eval/queries.yaml`.

### 1. Write `eval/queries.yaml` by hand (20 dev, 20 test)
- **What:** Copy [eval/queries.example.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/eval/queries.example.yaml) as a template and write your 40 v0 queries (about half synthetic `persona`, a third `adhoc`, the rest `hard` traps) into `eval/queries.yaml` before inspecting any search output. Never use real resumes.
- **Exact file:** `eval/queries.yaml` (committed to the repo once written).
- **Risk:** Low. Writing queries after seeing results introduces pooling/selection bias (`docs/EVAL.md`).
- **Rollback:** Edit or `git checkout -- eval/queries.yaml` before freezing/pooling.

### 2. Freeze the live corpus with `jobmatch eval snapshot` and upload to the private corpus repo
- **What:** Once ingestion has reached target scale (15k–30k postings) and `eval/queries.yaml` is written, export all active canonical postings to `eval/private/corpus.parquet` and `eval/snapshot_manifest.json`, then upload `eval/private/corpus.parquet` as a release asset in your private corpus repository (`EVAL_DATA_TOKEN` for CI) and commit only `eval/snapshot_manifest.json`.
- **Exact commands:**
  ```sh
  uv run jobmatch eval snapshot
  # Verify manifest contains no posting text, then commit eval/snapshot_manifest.json (never eval/private/).
  # Upload eval/private/corpus.parquet to your private eval-data repo release.
  ```
- **Risk:** Medium if `eval/private/` were ever force-added (`git ls-files` and `verify.sh` block `.parquet` and `eval/private/`).
- **Rollback:** Delete `eval/private/corpus.parquet` and `git checkout -- eval/snapshot_manifest.json`.

### 3. Build the blind labelling pool with `jobmatch eval pool`
- **What:** Build `eval/private/pool.jsonl` from the frozen snapshot inside an isolated temporary Postgres database (`DATABASE_URL` is used only as the server host to create/drop `jm_eval_*`; the live database is never read).
- **Exact command:**
  ```sh
  uv run jobmatch eval pool --seed 42
  ```
- **Risk:** Low. Creates and drops a temporary database `jm_eval_*`; fails safely if `eval/queries.yaml` is missing or the Parquet SHA-256 differs from `eval/snapshot_manifest.json`.
- **Rollback:** `rm -f eval/private/pool.jsonl`.

### 4. Label blind pairs and run the 10-day blind 10% regrade (T17)
- **What:** Run the Streamlit labelling app locally on `localhost:8501` (with `.streamlit/config.toml` and explicit `--server.address localhost --browser.gatherUsageStats false` so it never binds all interfaces or sends usage stats) against your frozen snapshot and blind pool to grade pairs (keys `0`–`3`) into `eval/qrels.csv`, then after at least 10 days switch to Regrade mode (`--mode regrade`) to blindly regrade a fixed random 10% as round 2 (`docs/LABELLING.md`).
- **Exact commands:**
  ```sh
  # Ensure the label dependency group is installed (also included in CI and make check)
  uv sync --locked --group label

  # Round 1 labelling (defaults: eval/queries.yaml, eval/private/pool.jsonl, eval/private/corpus.parquet, eval/qrels.csv)
  uv run --group label streamlit run eval/label_app.py --server.port 8501 --server.address localhost --browser.gatherUsageStats false

  # Round 2 blind 10% regrade (after >= 10 days; fixed sample persists in eval/private/regrade_sample.json across restarts)
  uv run --group label streamlit run eval/label_app.py --server.port 8501 --server.address localhost --browser.gatherUsageStats false -- --mode regrade
  ```
- **Risk:** Low. Appends rows to `eval/qrels.csv`, session metadata to `eval/private/label_sessions.jsonl`, and the fixed round-2 sample manifest to `eval/private/regrade_sample.json`; resumes both interrupted round-1 queries and round-2 regrades automatically.
- **Rollback:** Back up `eval/qrels.csv` first (`cp eval/qrels.csv /tmp/qrels.csv.bak`), then inspect and delete only the bad rows from `eval/qrels.csv` (never run `git checkout -- eval/qrels.csv`, which discards all uncommitted labels and fails when untracked). Delete `eval/private/regrade_sample.json` only if intentionally resetting an unstarted round-2 sample.

### 5. Run `make eval` (dev split) and milestone `make eval-test` (T18)
- **What:** After round-1 labelling (and checking `uv run jobmatch eval unjudged --min-judged 0.95` on dev), run `make eval` to generate the v0 dev ablation table and `eval/results/retrieval_dev.json`, then run the v0 milestone `make eval-test REASON="Phase 3 v0 milestone"` once to record `eval/results/retrieval_test.json` and append one entry (`date`, `commit`, `reason`) to `eval/results/test_runs.jsonl`.
- **Exact commands:**
  ```sh
  # Check judged@10 >= 0.95 on dev first
  uv run jobmatch eval unjudged --split dev --min-judged 0.95

  # Dev split evaluation (writes eval/results/retrieval_dev.json)
  make eval

  # Milestone test-split run (appends to eval/results/test_runs.jsonl; run only at milestones)
  make eval-test REASON="Phase 3 v0 milestone"
  ```
- **Risk:** Low for `make eval` (dev split only, no network, no LLM). Running `make eval-test` spends a milestone test-split check and appends a permanent audit line to `eval/results/test_runs.jsonl` (only run after round-1 labelling is complete).
- **Rollback:** `rm -f eval/results/retrieval_dev.json eval/results/retrieval_test.json` (or `git checkout -- eval/results/`). Never erase prior entries from `eval/results/test_runs.jsonl` once committed.

## Phase 4 (T19): Reranker model on the server, real-host rerank depth sweep, real-corpus HNSW recall sweep

Order: after Phase 2's first deploy and Phase 3's frozen corpus. `jobmatch models fetch` now downloads the pinned cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2` at revision `233902d25c44`, about 91 MB) next to the embedder, and the `Dockerfile` build stage already runs that command, so a rebuilt image carries both models.

### 1. Rebuild and redeploy with the reranker, then confirm search is not degraded
- **What:** Hybrid search now reranks the top `retrieval.rerank_depth` (40) candidates with a `retrieval.rerank_timeout_ms` (2500 ms) budget. If the model files are missing or wrong, search still works and reports `degraded: ["rerank_unavailable"]`; over budget it reports `["rerank_timeout"]`.
- **Exact commands (on the VM, in the repo):**
  ```sh
  git pull
  docker compose --profile prod up -d --build
  # Search as a signed-in user (key from the sign-up page) and check the degraded list is empty:
  curl -fsS -X POST "https://<your-domain>/v1/search" -H "Authorization: Bearer <your-api-key>" -H "Content-Type: application/json" -d '{"query": "python backend engineer"}' | python3 -c 'import json,sys; print(json.load(sys.stdin).get("degraded"))'
  ```
- **Risk:** Low. Expect `[]`. `["rerank_unavailable"]` means the image has no model files (rebuild); frequent `["rerank_timeout"]` means the VM is too slow at depth 40 (step 2).
- **Rollback:** Set `retrieval.rerank_depth` lower in `config/limits.yaml` (mounted read-only into the containers) and `docker compose --profile prod restart api`, or redeploy the previous commit.

### 2. Rerank depth sweep on the real host (PRD Phase 4: "Does reranking 40 candidates meet the latency target on 2 ARM cores?")
- **What:** Run `bench/rerank_sweep.py` on the VM against the live database (it only reads) to get rerank and total latency at depths 10, 20 and 40 on the deployment hardware. The committed `bench/results/rerank_sweep-2026-12-20.*` is a local Mac on made-up data and says so; it is not the answer to the PRD question.
- **Exact commands (on the VM, in the repo):**
  ```sh
  docker compose exec -T api python -m bench.rerank_sweep --out-dir /tmp/bench
  docker compose cp api:/tmp/bench/. bench/results/
  git add bench/results/rerank_sweep-*.json bench/results/rerank_sweep-*.md && git commit -m "Rerank depth sweep on the deployment VM"
  ```
- **Risk:** Low: read-only queries, about 3 x 20 x 3 searches. Run it outside the 01:17 UTC ingest. If depth 40 total p95 is over the 2.5 s target (PRD), lower `retrieval.rerank_depth` to 20 and record the choice in `docs/DECISIONS.md`.
- **Rollback:** Delete the result files; nothing else changes.

### 3. HNSW recall sweep on the real corpus
- **What:** Run `bench/hnsw_recall.py` against the live database (it only reads, apart from `ANALYZE` on `postings` and `posting_embeddings`) for recall@100 of HNSW against exact search at `ef_search` 40, 100 and 200, with and without a filter near 25% of rows. On the made-up 1,376-row corpus `ef_search=100` gave mean recall 0.951 (minimum 0.74 for one query); `docs/DECISIONS.md` #6 says to revisit pgvector settings if recall is under 0.95.
- **Exact commands (on the VM, in the repo):**
  ```sh
  docker compose exec -T api python -m bench.hnsw_recall --out-dir /tmp/bench
  docker compose cp api:/tmp/bench/. bench/results/
  git add bench/results/hnsw_recall-*.json bench/results/hnsw_recall-*.md && git commit -m "HNSW recall sweep on the real corpus"
  ```
- **Risk:** Low: about 20 x 2 exact scans plus 120 HNSW queries, and an `ANALYZE` (routine statistics refresh). If mean recall at `ef_search=100` is under 0.95, raise `retrieval.ef_search` (and check latency) or rebuild the index with higher `ef_construction`, and record the choice in `docs/DECISIONS.md`.
- **Rollback:** Delete the result files; nothing else changes.

---

## Phase 4 (T20): Private corpus release, `EVAL_DATA_TOKEN` secret, baseline commit, and broken-PR link

Order: complete steps 1–4 in order after Phase 3 (`eval/queries.yaml`, `eval/snapshot_manifest.json`, `eval/qrels.csv`, and `eval/private/corpus.parquet`) and Phase 4 T19 (`rerank_depth` confirmed on the real host).

### 1. Create the private corpus repository and upload `corpus.parquet` as a release asset
- **What:** Create a **private** GitHub repository (defaults in `.github/workflows/ci.yml` to `aravkp/job-match-engine-eval-data`; override with repository variable `EVAL_CORPUS_REPO` if named differently) and upload `eval/private/corpus.parquet` (never commit it to the public repo) as a release asset named `corpus.parquet`.
- **Exact commands / click-path:**
  ```sh
  # Create the private repo once on GitHub (or via gh):
  gh repo create aravkp/job-match-engine-eval-data --private

  # Upload the frozen snapshot produced by `jobmatch eval snapshot`:
  gh release create v0-corpus eval/private/corpus.parquet \
    --repo aravkp/job-match-engine-eval-data \
    --title "v0 frozen corpus snapshot" \
    --notes "Private corpus snapshot matching eval/snapshot_manifest.json in aravkp/job-match-engine."
  ```
- **Risk:** High if uploaded to a public repo (third-party posting text must remain private). Verify `gh repo view aravkp/job-match-engine-eval-data --json isPrivate` returns `true` before uploading.
- **Rollback:** `gh release delete v0-corpus --repo aravkp/job-match-engine-eval-data --yes` (or delete the private repo).

### 2. Add the `EVAL_DATA_TOKEN` secret to the public repository
- **What:** Create a fine-grained GitHub personal access token scoped **read-only (`Contents: Read`)** to the private corpus repository (`aravkp/job-match-engine-eval-data` only), and store it as `EVAL_DATA_TOKEN` in the public repository's GitHub Actions secrets. Pull requests from forks never receive this secret and run only the synthetic smoke gate (`make eval-gate-smoke`).
- **Exact click-path:**
  1. GitHub -> **Settings** (personal) -> **Developer settings** -> **Personal access tokens** -> **Fine-grained tokens** -> **Generate new token** -> Resource owner: your account -> Repository access: **Only select repositories** (`job-match-engine-eval-data`) -> Permissions: **Contents: Read-only**.
  2. Public repository (`aravkp/job-match-engine`) -> **Settings** -> **Secrets and variables** -> **Actions** -> **New repository secret** -> Name `EVAL_DATA_TOKEN`, paste the token. (If your private repo has a different name or tag, set Actions repository variables `EVAL_CORPUS_REPO` and/or `EVAL_CORPUS_TAG`.)
- **Risk:** Low when scoped strictly to read-only Contents on the private corpus repo. Without `EVAL_DATA_TOKEN`, CI runs only the smoke gate and prints `"Full eval gate not checked: EVAL_DATA_TOKEN is not set"`.
- **Rollback:** Delete `EVAL_DATA_TOKEN` from repository Actions secrets and revoke the fine-grained token.

### 3. Write `eval/baseline.json` as its own commit with a reason
- **What:** After `make eval` (dev split) succeeds with `judged@10 >= 0.95` for both `hybrid_cross_encoder` and `hybrid`, generate `eval/baseline.json` using `jobmatch eval baseline` and commit it in its own commit stating the reason (`docs/EVAL.md` / `CLAUDE.md` rule 6). Never run this against the test split.
- **Exact commands:**
  ```sh
  # Check dev coverage and run dev eval first:
  uv run jobmatch eval unjudged --split dev --min-judged 0.95
  make eval

  # Write eval/baseline.json from the dev results (no posting text is included):
  uv run jobmatch eval baseline \
    --from-results eval/results/retrieval_dev.json \
    --out eval/baseline.json \
    --reason "Phase 4 baseline after cross-encoder reranking (rerank_depth=$(grep rerank_depth config/limits.yaml | awk '{print $2}'))"

  # Inspect eval/baseline.json, then commit it on its own:
  git add eval/baseline.json
  git commit -m "Record Phase 4 dev eval baseline after cross-encoder reranker"
  git push
  ```
- **Risk:** Low (`eval/baseline.json` stores only aggregate metrics, query IDs, and snapshot SHA-256). Until `eval/baseline.json` exists, the full CI gate prints `"not checked: no baseline yet, the author writes it"` and exits non-zero.
- **Rollback:** `git revert <baseline-commit-sha>` (do not silently overwrite `eval/baseline.json` to make a failing PR pass; only update in a separate commit with a documented reason).

### 4. Open a deliberately broken pull request, verify CI fails, and link it in `README.md`
- **What:** Satisfy the Phase 4 exit check (`PRD.md`: "A deliberately broken ranking makes CI fail (link the failed run in the README)") by opening a temporary PR from a branch that intentionally breaks ranking, confirming the CI gate fails red, pasting the failed Actions run URL into `README.md`, and closing the PR without merging.
- **Exact commands / click-path:**
  ```sh
  git checkout -b test/deliberate-ci-gate-failure main
  # Example: invert RRF score ordering in src/jobmatch/search/fusion.py (or disable cross-encoder / reverse scores)
  # Commit and push ONLY to test/deliberate-ci-gate-failure, then open a PR against main:
  git push -u origin test/deliberate-ci-gate-failure
  gh pr create --base main --head test/deliberate-ci-gate-failure \
    --title "Test: deliberately broken ranking to verify CI eval gate" \
    --body "Intentional regression check for Phase 4 exit check; do not merge."
  ```
  1. Wait for the **CI** workflow run on that PR to fail on `eval-gate-smoke` (and `full-gate` if `EVAL_DATA_TOKEN` is set).
  2. Copy the failed workflow run URL (`https://github.com/aravkp/job-match-engine/actions/runs/<run-id>`) and replace `[Here is one that did](TBD)` in [README.md](file:///Users/aravkapoor/job-match-engine-autopilot/README.md) with that link on `main`.
  3. Close the test PR without merging and delete the remote/local branch:
     ```sh
     gh pr close test/deliberate-ci-gate-failure --delete-branch
     git checkout main
     ```
- **Risk:** Low. The test branch is never merged into `main`.
- **Rollback:** `gh pr close test/deliberate-ci-gate-failure --delete-branch`; `git checkout -- README.md`.

---

## Phase 5 (T22–T23): Extraction labelling, `make eval-llm`, enabling winning LLM fields, and real-corpus filter eval

Order: complete after Phase 1–3 (`config/fx.yaml`, `config/boards.yaml` with `hn`, frozen corpus snapshot `eval/private/corpus.parquet` + `eval/snapshot_manifest.json`) and after setting `GEMINI_API_KEY` locally. Never commit `eval/private/` or posting text.

### 1. Hand-label 80–150 postings in extraction mode (`eval/labels/extraction.jsonl`)
- **What:** Stratify a sample of 80–150 postings from the frozen corpus by source (giving extra weight to Hacker News `"Who is hiring"` comments per `docs/EVAL.md`), and label original posting text only via Streamlit extraction mode into `eval/labels/extraction.jsonl`.
- **Exact commands:**
  ```sh
  uv sync --locked --group label
  uv run --group label streamlit run eval/label_app.py \
    --server.port 8501 --server.address localhost --browser.gatherUsageStats false \
    -- --mode extraction --extraction-labels eval/labels/extraction.jsonl
  # Inspect eval/labels/extraction.jsonl (contains posting_id, label fields, timestamps, grader — never posting text), then commit it:
  git add eval/labels/extraction.jsonl
  git commit -m "Add hand-labelled extraction evaluation set"
  ```
- **Risk:** Low (`eval/labels/extraction.jsonl` stores only structured ground-truth fields and `posting_id`/`content_hash`, no posting text).
- **Rollback:** Restore or edit `eval/labels/extraction.jsonl` (or `git checkout -- eval/labels/extraction.jsonl` if committed).

### 2. Fill `config/fx.yaml` and run `make eval-llm` (extraction eval: rules vs 1/req vs 8/req)
- **What:** Populate real static FX rates in `config/fx.yaml` (recording `as_of` and `source`), set `GEMINI_API_KEY` and `DATABASE_URL` in `.env`, run `make eval-llm` to run `gemini-3.5-flash-lite` at batch size 1 (`p1-batch1`) and batch size 8 (`p1`) with responses cached in Postgres `llm_cache`, and inspect `eval/results/extraction.json`. Subsequent cache-only re-runs work with `make eval-llm CACHE_ONLY=1` at 0 API requests.
- **Exact commands:**
  ```sh
  # With GEMINI_API_KEY and DATABASE_URL in .env:
  make eval-llm
  # Re-run from cache only (0 requests):
  make eval-llm CACHE_ONLY=1
  ```
- **Risk:** Medium on free-tier RPD (up to ~150 + ~19 = ~169 requests if uncached on 150 postings; cached on `(model, prompt_version, schema, content_hash)` so re-runs cost 0).
- **Rollback:** `rm -f eval/results/extraction.json` (or `git checkout -- eval/results/extraction.json`).

### 3. Switch on only the `extraction.llm_fields_enabled` fields that beat rules, and re-run `make eval` for the filter eval table
- **What:** Compare per-field F1 (and invented-values counts) in `eval/results/extraction.json`. In `config/limits.yaml` under `extraction.llm_fields_enabled`, switch to `true` only the fields whose measured F1 beats the rules extractor (if `batch_size=8` loses material F1 vs `batch_size=1`, lower `extraction.batch_size` and record in `docs/DECISIONS.md`). Then run `make eval` (dev split) to populate the real-corpus `Hard-constraint filter eval` table (`No filter`, `Rules filters`, `LLM filters`) in `eval/results/retrieval_dev.json`, and update `README.md`.
- **Exact commands:**
  ```sh
  # Edit config/limits.yaml -> extraction.llm_fields_enabled for winning fields only
  make eval
  ```
- **Risk:** Low (`rules` values remain the fallback whenever LLM quota is spent or key is absent; `config/limits.yaml` changes are reversible).
- **Rollback:** Set `extraction.llm_fields_enabled` flags back to `false` in `config/limits.yaml` and re-run `make eval`.

---

## Phase 6 (T24–T25): Second labelling round to 75 queries, 10-day regrade kappa, and real-corpus personalisation eval

Order: complete after Phase 3–5 (`eval/queries.yaml` v0 40 queries and frozen `eval/private/corpus.parquet` exist). Do not add new postings to the frozen v0 snapshot when expanding to 75 queries (`docs/EVAL.md`).

### 1. Expand `eval/queries.yaml` by hand to 75 queries (20 dev, 55 test) and label pools
- **What:** Write 35 additional `test` queries by hand in `eval/queries.yaml` (keeping `dev` at 20 and `test` at 55 per `docs/EVAL.md`, before looking at any search results), rebuild pools with `jobmatch eval pool`, and blind-label the new pairs in `eval/qrels.csv` using Streamlit (`round=1`).
- **Exact commands:**
  ```sh
  # After adding the 35 test queries to eval/queries.yaml:
  uv run jobmatch eval pool --split test
  uv run --group label streamlit run eval/label_app.py \
    --server.port 8501 --server.address localhost --browser.gatherUsageStats false
  # Verify dev and test coverage >= 0.95:
  uv run jobmatch eval unjudged --split dev --min-judged 0.95
  ```
- **Risk:** Low (`eval/queries.yaml` and `eval/qrels.csv` hold only queries, posting IDs, and grades, never posting text).
- **Rollback:** `git checkout -- eval/queries.yaml eval/qrels.csv`.

### 2. Regrade a blind 10% sample after at least 10 days for self-agreement (linear-weighted kappa)
- **What:** Wait at least 10 days after finishing round 1 grading (`docs/LABELLING.md`), then run the blind regrade mode (`round=2`) and verify linear-weighted kappa is `>= 0.6` (`< 0.5` requires tightening labelling rules and regrading before trusting metrics).
- **Exact commands:**
  ```sh
  uv run --group label streamlit run eval/label_app.py \
    --server.port 8501 --server.address localhost --browser.gatherUsageStats false \
    -- --mode regrade
  # Report linear-weighted kappa and dev cold-start / simulated-feedback numbers:
  make eval
  ```
- **Risk:** Low (`round=2` rows do not overwrite `round=1` in `eval/qrels.csv`, and metric computation keeps `round=1` as primary ground truth).
- **Rollback:** Remove `round=2` rows from `eval/qrels.csv` (or `git checkout -- eval/qrels.csv`).

### 3. Optionally tune `feedback.positive_weight` / `negative_weight` on dev only, then re-run `make eval`
- **What:** Run `eval.retrieval.tune_feedback_weights(..., split="dev")` on your frozen dev snapshot (never on `test`) if you want to adjust `feedback.positive_weight` (`0.75`) or `feedback.negative_weight` (`0.15`) in `config/limits.yaml`, then run `make eval` and record the dev cold-start slices, simulated-feedback comparison, and kappa in `README.md`.
- **Exact commands:**
  ```sh
  make eval
  # At a Phase 6 milestone only, run test once with an explicit reason:
  make eval-test REASON="Phase 6 milestone: 75 queries + personalisation eval"
  ```
- **Risk:** Low when tuning strictly on `dev` and keeping `make eval-test` to rare milestone runs logged in `eval/results/test_runs.jsonl`.
- **Rollback:** Restore `feedback:` weights in `config/limits.yaml` to `0.75` / `0.15`.

---

## Phase 7 (T26–T28): Author scenarios, injected postings, judge model & calibration labels, and `make eval-llm`

Order: complete after Phase 0 (`llm.judge_model` chosen from a different family than `llm.default_model` and recorded in `config/limits.yaml`), Phase 3 (`eval/private/corpus.parquet`), and Phase 5 (`eval/labels/extraction.jsonl`). Never commit third-party posting text or `eval/private/agent_cache/`.

### 1. Configure a different-family `llm.judge_model` in `config/limits.yaml`
- **What:** Set `llm.judge_model` in [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) (and add its `llm.models.<judge_model>` limits entry) to a model from a different family than `llm.default_model` (e.g. Gemma 4 or a local model, never another Gemini model — `eval/judge.py` refuses same-family models).
- **Exact file:** [config/limits.yaml](file:///Users/aravkapoor/job-match-engine-autopilot/config/limits.yaml) (`llm.judge_model` and `llm.models`).
- **Risk:** Low. If the hosted different-family judge fails JSON reliability in Phase 0 probe 4, use a local model and document it in `docs/DECISIONS.md`.
- **Rollback:** `git checkout -- config/limits.yaml`.

### 2. Write 40 scenarios + 10 injected postings in `eval/scenarios/` and 120 judge labels in `eval/labels/judge.jsonl`
- **What:** Author 40 scripted scenarios (single search, refinement over turns, comparison, preference change, impossible request, missing info, and 10 injection scenarios with 10 injected postings using made-up text) under `eval/scenarios/`, plus 120 hand-labelled explanations (`40` `split="dev"` to tune the prompt, `80` `split="test"` to calibrate TPR/TNR/kappa) in `eval/labels/judge.jsonl`. Also hand-check 50 agent answer sentences to measure how many unsupported claims the deterministic checker misses (`docs/EVAL.md`).
- **Exact files:** `eval/scenarios/` (`*.yaml` / `*.json`) and `eval/labels/judge.jsonl`.
- **Risk:** Low when written with synthetic/author-owned text (no third-party posting text committed to git).
- **Rollback:** `rm -rf eval/scenarios eval/labels/judge.jsonl` (or `git checkout`).

### 3. Run `make eval-llm` (extraction, agent, and judge) and record results
- **What:** Export `GEMINI_API_KEY` and `DATABASE_URL` in `.env`, run `make eval-llm` (running extraction eval, 3-trial agent eval cached under `eval/private/agent_cache/<commit>/`, and judge calibration), inspect `eval/results/agent_eval.json` and `eval/results/judge.json`, and record the measured rates in `README.md`. Re-runs cost 0 API calls via `make eval-llm CACHE_ONLY=1` (or pass `--scenario-id` to `python -m eval.agent_eval` to run in parts across days).
- **Exact commands:**
  ```sh
  make eval-llm
  # Re-run from cache only (0 API requests):
  make eval-llm CACHE_ONLY=1
  ```
- **Risk:** Medium on free-tier RPD (~360 agent calls across 40 scenarios × 3 trials, plus 80 judge calls); per-trial caching by `(scenario, trial, commit)` and `llm_cache` prevent duplicate spend if interrupted.
- **Rollback:** `rm -f eval/results/agent_eval.json eval/results/judge.json` (or `git checkout -- eval/results/`).

---

## Phase 8 (T29): 100k local scale benchmark (`make bench`)

Order: complete locally once your ingested corpus (and/or `eval/private/corpus.parquet`) is ready and before filling the Scale table in `README.md` (T31). Run locally only — never against free hosted Postgres (Neon Free's 1 GB storage limit is smaller than the 100k database).

### 1. Run the 100k benchmark locally against Postgres
- **What:** Run `make bench` (`BENCH_N=100000`), which creates a temporary `jm_bench_*` database on your local Postgres server, loads real active canonical postings (from `$DATABASE_URL` or `eval/private/corpus.parquet` when present) plus made-up postings with clustered random unit vectors up to `100,000`, measures first-stage hybrid latency (`p50`/`p95`), database and HNSW index sizes, and HNSW `recall@100` against exact search, writes `bench/results/latency-<UTC date>.json` and `.md` (keeping measured and extrapolated numbers in separate fields), and drops `jm_bench_*`.
- **Exact commands:**
  ```sh
  # Ensure local Postgres is running and DATABASE_URL points to it (e.g., postgresql://postgres@localhost:5432/jobmatch):
  make bench
  # Or specify a separate source database for real postings:
  # uv run python -m bench.latency --n 100000 --database-url "$DATABASE_URL" --source-database-url "$REAL_DATABASE_URL"
  ```
- **Expected time and disk use** (grounded in our 10k synthetic benchmark [bench/results/latency-2026-12-21.json](file:///Users/aravkapoor/job-match-engine-autopilot/bench/results/latency-2026-12-21.json) and [docs/DEPLOY.md](file:///Users/aravkapoor/job-match-engine-autopilot/docs/DEPLOY.md)):
  - **Expected time:** ~7–15 minutes locally (10k load took `39.1 s` and total 10k run took `~46 s`; incremental HNSW index inserts grow super-linearly with `O(N log N)` and exact-search recall checks scan 100k rows 40 times).
  - **Expected disk use:** ~`1.14 GiB` (`1,136 MiB` extrapolated from `113.64 MiB` at 10k / `11.64 KiB/posting`, including ~`112 MiB` for `posting_embeddings_m1_hnsw`, matching `docs/DEPLOY.md`'s measured `1,106 MB`); keep at least `2 GiB` of free disk space for transient WAL/temp files before `jm_bench_*` is dropped.
- **Risk:** Low. Runs inside an isolated temporary database `jm_bench_<pid>_<hex>` and drops it on exit; refuses to write into any database containing non-synthetic postings. Never run on the Oracle VM during live traffic or against Neon Free.
- **Rollback:** `rm -f bench/results/latency-*.json bench/results/latency-*.md` (or `git checkout -- bench/results/`). If an interrupted run left a `jm_bench_*` database behind, drop it with `dropdb <db_name>`.
