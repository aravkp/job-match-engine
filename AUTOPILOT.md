# Build autopilot

PRD.md phases 0-8, turned into 31 tasks that Claude works through with nobody present. Written 16 December 2026.

    cd ~/job-match-engine-autopilot && autopilot/start.sh     # run until nothing is left
    autopilot/start.sh --once                                # one task, then stop
    NO_AGY=1 autopilot/start.sh                              # Claude only, no Gemini at all
    AGY_FALLBACK=claude autopilot/start.sh                   # use Claude while agy is out of quota, instead of waiting
    touch .autopilot/STOP                                    # stop after the current session
    node autopilot/task.mjs list                             # where things stand
    node autopilot/task.mjs retry T05                        # put a blocked task back

Leave the Mac plugged in with the lid open. If the run stops for any reason, run the first command again and it carries
on from where it was. Usage limits are waited out automatically.

| File | What it is |
|---|---|
| `autopilot/tasks.json` | Every task: what to build and how it is judged |
| `autopilot/STATUS.md` | Progress, updated after each task |
| `autopilot/RELEASE-QUEUE.md` | Finished work that needs a person to switch it on, with steps, risk and rollback |
| `autopilot/evidence/` | Per task: plan, what was built, how it was checked, choices made. `phase-N.md` closes each phase |
| `autopilot/refs/` | Put reference material here (screenshots, notes) |

## How it works

Each task gets a fresh builder session, then a separate verifier session that tries to break it and passes or fails it.
A failure goes back with notes. After three attempts the task is parked and the run moves on to whatever does not depend
on it. Nothing counts as done until `autopilot/verify.sh` passes on the committed tree. That means ruff, ruff format,
strict mypy, migrations up/down/up and pytest on a throwaway Postgres, the smoke eval once it exists, and the hard rules a
script can check: no LLM import on the search path, no model names in code, no secrets, corpus, model or data files tracked.

**Claude usage is kept low by giving agy everything it can do.** agy is Gemini through Google's Antigravity CLI. It uses
none of the Claude allowance and sends the code it reads to Google. The same limits apply to it through `.agents/hooks.json`.

| Step | Who | Claude usage |
|---|---|---|
| Build, all three attempts | agy (every task is marked `"builder": "agy"`) | none |
| Gate before any check | the runner reruns `verify.sh` itself; a failing tree goes back to the builder | none |
| Pre-check | off since DECISIONS #44 (`AGY_PRECHECK=1` turns it back on): agy, with the verifier's instructions | none |
| Final check | Claude; decides every pass. Fixes Markdown-only problems itself and passes, rather than sending the task back (#44). Sonnet for routine tasks (`"verifier": "sonnet"`), Opus for the rest, at medium effort | one session |

So a task agy gets right costs one Claude session (the final check), and Claude never builds (DECISIONS #31). A task agy
cannot finish in three attempts is parked as blocked for you. If agy says a task is blocked, that costs an attempt and
the task goes back to agy with its own reason. When agy is out of quota it rests until the reset time agy reports (30 minutes when it
gives none, or when it fails to start) and the runner waits, with no limit on waits; if agy's safety guard stops answering, the run
stops and tells you. agy may run `autopilot/verify.sh` outside its terminal sandbox (an allow rule in the settings
`run.mjs` passes it), since the throwaway Postgres cannot run inside it.

The verifier fails a task only for an unmet acceptance line, a broken hard rule or privacy hole, a crash or unbounded
time, a false claim, a test that does not test what it says, or a wrong result on ordinary input. Wrong results found by
hunting for unusual inputs go in the passing note as known limitations (DECISIONS #30, #31).

Routine tasks (setup, adapters, queue, rules extractor, embedder, ingest command, pages, Docker files, labeller, rerank
and recall sweep, LLM extractor, feedback and recommendations, agent tools, benchmark, metrics and MCP) are checked by
Sonnet. Ranking honesty, the eval, the CI gate, expiry, dedup, privacy, answer validation, the agent eval, the final
README pass, redaction (T04) and the API with auth (T13) are checked by Opus.

Settings: `CLAUDE_REBUILD=1` gives Claude Opus the last build attempt again; `AGY_FALLBACK=claude` uses Claude while agy
is out of quota; `MAX_AGY_WAITS` caps the waits; `AGY_BUILD_ATTEMPTS` (default 3); `VERIFIER_EFFORT` (default medium);
`NO_AGY_PRECHECK=1`; `NO_AGY=1` (Claude does everything; `"model"` in a task then picks the first build's model).

**Where the work goes.** Work happens in `~/job-match-engine-autopilot` on branch `autopilot/build`. That clone's only
remote is your local repo, `~/Downloads/job-match-engine`. After the verifier passes a task, the runner (never a session)
copies the branch to the local repo and pushes it from there to GitHub (`aravkp/job-match-engine`, public). `main` is
never touched; merge `autopilot/build` yourself when you have reviewed a phase.

**A run cannot** push, deploy, build images, touch a real database or server, call Gemini, fetch from job sites, run the
test split, or write labels, queries, scenarios, the baseline, the board list or exchange rates. Sessions get no keys,
no `DATABASE_URL` and no GitHub remote. A guard hook refuses the rest, and the runner stops if any harness or
author-owned file changes. Those steps wait in the release queue.

## Order

| Phase | Tasks |
|---|---|
| 0. Setup and probes | T01-T03 |
| 1. Ingestion | T04-T11 |
| 2. Search, deploy files | T12-T15 |
| 3. Eval v0 tooling | T16-T18 |
| 4. Rerank and CI gate | T19-T20 |
| 5. LLM extraction | T21-T23 |
| 6. Profiles and privacy | T24-T25 |
| 7. Agent | T26-T28 |
| 8. Scale and launch | T29-T31 |

Related small tasks are merged (31 rather than 39) so there are fewer sessions to start and fewer final checks. A merged
task's spec is split into PART 1, PART 2.

Each phase's last task writes `autopilot/evidence/phase-N.md`: the exit checks with evidence or "needs the author", what
is uncertain, and three interviewer questions. Answer those yourself before you merge the phase.

CLAUDE.md says to wait for approval before each phase. In a run, the task list is the approved plan, so sessions write
their plan at the top of their evidence file instead. Review the evidence before merging.

## Defaults used where the docs were open

To change one, edit it here before the task runs.

- **D1 Public repo, no posting text.** Fixtures are written by hand in the documented response shapes, with made-up
  companies (Examplecorp, Acme Labs) and made-up text. Sessions do not fetch from job sites at all, even allowed ones.
  Probe scripts are written; you run them.
- **D2 No Gemini in a run.** Everything LLM-side is tested against `llm/fake.py` with responses written by hand in the
  SDK's shape. You run the probes and `make eval-llm`.
- **D3 Local database.** Postgres.app 18 with pgvector 0.8.1 on this Mac; production and CI are Postgres 17 with
  pgvector 1.0 (`pgvector/pgvector:1.0.0-pg17`). SQL must work on both; `hnsw.iterative_scan` is always set explicitly.
  There is no Docker here, so image builds and `docker compose` checks wait in the queue.
- **D4 Model files.** bge-small-en-v1.5 and ms-marco-MiniLM-L6-v2 as ONNX, downloaded from Hugging Face into `models/`
  (ignored by git) and pinned by SHA-256 in `config/limits.yaml`. This is the only download a run makes, apart from
  Python packages.
- **D5 Smoke eval data.** `tests/fixtures/eval_smoke/` is a made-up corpus with made-up queries whose grades come from
  how the generator built each posting, never from anyone's judgment. Every file and output says SYNTHETIC. It tests
  the harness and gates CI on forks. It is never copied into `eval/` and never reported as a result.
- **D6 Pages.** Server-rendered Jinja with HTMX (vendored, no CDN), one plain CSS file, system fonts, no JS or CSS
  framework, readable at 360 px, working without JavaScript for search. Posting text is always autoescaped. A banner says
  when data is made up. A contact line for companies that want to be removed.
- **D7 Config.** New keys may be added to `config/limits.yaml` (model files and hashes, thresholds, rate limits, the
  User-Agent contact URL, which defaults to the GitHub repo). Existing values are never changed. `config/fx.yaml` and
  `config/boards.yaml` are yours; until you fill them, salaries in other currencies stay unknown and ingestion has no boards.
- **D8 Dependencies.** Expected set: fastapi, uvicorn, psycopg (binary, pool), alembic with sqlalchemy (migrations only),
  pydantic, pydantic-settings, typer, httpx, jinja2, onnxruntime, tokenizers, numpy, pyarrow, ranx, bm25s, datasketch,
  google-genai, a pure-Python PDF parser, streamlit (labeller group), mcp (T30); respx and pytest for tests. No torch, no
  agent framework, no Redis or Celery. Anything that is new infrastructure needs your approved DECISIONS entry, so the
  task blocks instead.
- **D9 Reference project.** `reference/argument-cartographer/` is not here, so sessions write the LLM client, cache and
  parser registry fresh. Copy it in before T21 if you want them to adapt it.
- **D10 Labels and evals.** Code that needs your queries, labels, scenarios or baseline stops with a message naming the
  file. Sessions never run the test split.

## Only you can do these

1. Put real AI Studio limits and the date in `config/limits.yaml`; run the probe scripts (T03) and paste results into
   `docs/DECISIONS.md`.
2. Fill `config/boards.yaml` (150-300 boards, India hirers marked) and `config/fx.yaml`; run `jobmatch boards check`
   and `make ingest`; eyeball 10 postings per source; check 50 dedup pairs into `eval/labels/dedup_pairs.csv`.
3. Oracle account, VM, DNS, deploy, backups, restore drill (release queue).
4. Write the eval queries before seeing results, freeze the corpus, label; private corpus repo and `EVAL_DATA_TOKEN`;
   write `eval/baseline.json` as its own commit.
5. Extraction labels (`eval/labels/extraction.jsonl`), 40 agent scenarios and 10 injected postings (`eval/scenarios/`),
   120 judge labels (`eval/labels/judge.jsonl`).
6. Run `make eval-llm`, `make bench` at 100k, and milestone `make eval-test` runs.
7. Review each phase's evidence, answer its three questions, merge `autopilot/build` into `main`.
8. Find users.
