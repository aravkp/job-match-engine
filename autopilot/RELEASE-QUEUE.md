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
