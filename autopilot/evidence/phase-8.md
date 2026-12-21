# Phase 8 report: scale, hardening, launch

Tasks T29 to T31 on `autopilot/build`. The unattended run had no real postings, no Gemini key, no labels and no server, so every result that needs them stays TBD. What exists is the tooling to produce those results and checks that stop made-up numbers from passing as real ones.

PRD Phase 8 build list: 100k benchmark, status page, restore drill, final test-split run, README, demo GIF, outreach to users.

| Item | Built in the run | Left to the author (release queue step) |
|---|---|---|
| 100k benchmark | `make bench`: `bench/load_synthetic.py` and `bench/latency.py` (T29). Measured and extrapolated numbers are kept in separate fields | The real-data run (40) |
| Status page | `/status` and `/metrics`, admin only (T30) | Checking them on the server (20) |
| Restore drill | `scripts/backup.sh` and `scripts/restore.sh` (T15), and the runbook [docs/RESTORE.md](../../docs/RESTORE.md) (T31) | The drill itself, timed (19) |
| Final test-split run | `make eval-test` (T18), which appends to `eval/results/test_runs.jsonl` | The run. The autopilot never ran the test split: `eval/results/` does not exist |
| README | `scripts/check_readme.py`, run by `tests/test_readme_check.py` (T31) | Filling it from results files (43) |
| Demo GIF | `scripts/record_demo.py` (T31) | Recording it on the live service (42) |
| Outreach to users | Nothing | All of it |
| MCP server (P2) | `python -m jobmatch.mcp_server`, read-only (T30) | Optional: connecting it (41) |

## Exit checks (PRD section 8, Phase 8)

### 1. Benchmark table separates measured from extrapolated numbers
- **Built and checked.** `bench/latency.py` writes `measured` and `extrapolated` as separate top-level fields. The Markdown report has a "Measured" table and an "Extrapolated (not measured)" table, and says which method was used.
- [bench/results/latency-2026-12-21.md](../../bench/results/latency-2026-12-21.md) is the committed example. It is 10,000 postings, all made up, on a Mac, and the file says so in its "Data origin" line.
- **Needs the author:** the 100k run with real postings (release queue step 40).

### 2. README has no empty cells and every number links to a results file
- **The rule is checked by machine.** `scripts/check_readme.py` reads the README's Results section, including its sub-sections.
  - A cell with a number must link to an existing file in `eval/results/` or `bench/results/`.
  - The linked file must not be made-up or smoke data.
  - `tests/test_readme_check.py` runs it on the real README (it passes) and fails it on planted cells: a bare number, a number with TBD, a link to a missing file, a link to a made-up file, a link outside the results folders, and a `[SYNTHETIC]` line.
  - A test also confirms that every committed `bench/results/` file is refused, because they are all made-up data.
  - `--final` adds the launch condition: no TBD and no empty cell.
- **Not met yet, and it should not be.** `check_readme.py --final` fails today, because every result is TBD. Rule 4: TBD stays until a results file exists. Release queue step 43 lists what fills each cell.

## What is uncertain
1. **Whether the service meets its targets on the real VM.** All latency numbers are from a Mac on made-up data. HNSW recall@100 at `ef_search` 100 also looks shaky:
   - It was 0.951 mean on 1,376 made-up rows ([hnsw_recall](../../bench/results/hnsw_recall-2026-12-20.md)).
   - It was 0.854 mean (minimum 0.16) on 10,000 made-up clustered vectors ([latency](../../bench/results/latency-2026-12-21.md)).
   - DECISIONS #6 says to revisit pgvector settings below 0.95. The clustered vectors are not real embeddings, so the real-corpus sweep (step 27) decides.
2. **Whether a backup restores.** The scripts are tested on local folders and throwaway databases, but no real off-machine backup has been restored. The drill (step 19, docs/RESTORE.md) is the only proof.
3. **Whether the demo flow survives real data and a real key.** The recorder ran end to end on the preview, where chat gives its resting fallback. With a key, the assistant's answer may take longer than the default 1.5 s wait (`--chat-wait-ms`).

## Three questions an interviewer might ask
1. **How do you stop a made-up number from reaching your README?** A test runs `scripts/check_readme.py`. A number in a results cell needs a link to a real file in `eval/results/` or `bench/results/`, and any file that says synthetic, made-up or smoke is refused. The unattended build's own benchmark files are refused by that rule, and a test checks it.
2. **Why does `/metrics` read from Postgres instead of keeping counters in the process?** Ingestion runs, search stage times and LLM calls are already rows in Postgres, so every API process reports the same numbers and they survive restarts. Only the HTTP error counts are per process, and the page says so. A shared counter would need a new service.
3. **What does your restore drill measure, and what counts as success?**
   - It measures two things: time to restore and serve (the recovery time), and the age of the last nightly backup (the recovery point).
   - Success means the SHA-256 is checked, every table's row count matches the live database, the HNSW index exists, and the restored copy answers `/readyz` and a search with nothing degraded.
