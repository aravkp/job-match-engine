# What broke and how it was fixed

Add an entry when it happens, not from memory at the end. The best three go into the README.

## Template

### Short title (date)
- **Symptom:** what was seen, with a number
- **Cause:**
- **Fix:** link to the commit
- **Prevented by:** the test, gate or alert that would catch it now

### Safe expiry trusted a missing or stale baseline (2026-12-16)
- **Symptom:** in a review on a throwaway Postgres, a board that returned 10 valid postings plus 1 malformed one for two runs, and then only 1 posting for two runs, finished with 1 active and 9 expired. Earlier, three empty fetches in a row had also expired a whole board.
- **Cause:** the fetch-ratio guard compared against the "previous successful run". (1) Runs that were themselves blocked by the guard counted as previous runs, so the baseline shrank to the bad count. (2) When no trusted run existed (every earlier run was `partial`), the gate called it a first run and applied expiry with no check, although 10 postings were already active. Duplicate IDs in one fetch also inflated the count the guard saw.
- **Fix:** the baseline comes only from `success` runs that applied expiry (DECISIONS #19, commit a9ed5ed). The gate also requires the distinct-posting count to reach the ratio of the board's active postings before the run (DECISIONS #20, commit 509dbf0).
- **Prevented by:** `tests/test_ingest_upsert_expire.py`: `test_consecutive_empty_fetches_do_not_poison_baseline_or_expire`, `test_repeated_40_percent_fetches_do_not_poison_baseline_or_expire`, `test_tiny_success_runs_after_only_partial_runs_expire_nothing`, `test_tiny_success_after_growth_through_partial_runs_expires_nothing`, `test_expiry_gate_counts_distinct_postings_not_duplicates`.

### Scheduler same-day retry storm, poison job reclaim loop, and lost-lock commits (2026-12-16)
- **Symptom:** Against throwaway Postgres with mocked HTTP: (1) a 404 board caused 120 ingest passes/requests/failed `source_runs` rows in 10 simulated minutes (5 s poll), and missing `boards.yaml` looped every 5 s; a `partial` run also re-fetched 3 more times after restarting `DailyScheduler` the same day; (2) a job claimed 12 times past 15 min without `complete_job`/`fail_job` stayed `status = 'running'` with `attempts = 12` (max 3); (3) when a second connection stole `jobs.locked_by` while a handler ran, `Worker._execute_one` still committed the handler's DB writes and logged `worker.job.completed`.
- **Cause:** (1) `DailyScheduler.is_due` checked only `status = 'success'` in `source_runs`, and `run_if_due` recorded `_last_run_date` only on success; (2) `max_attempts` was enforced only in `fail_job`, not during stale-lock reclaim in `claim_jobs`; (3) `_execute_one` ignored `complete_job(...) == False` instead of rolling back the transaction.
- **Fix:** Added `get_last_source_run_attempt` (`max(started_at)` across all `source_runs`) + `record_attempt` in `run_if_due` (`finally` block, excluding `skipped_locked`), `dead_letter_stale_jobs`/`dead_letter_stale_jobs_at` + `attempts < max_attempts` in `claim_jobs_at`, and pre-handler `has_job_lock` + `_JobLockLostError` rollback in `Worker._execute_one` (DECISIONS #21-#23).
- **Prevented by:** `tests/test_scheduler.py` (`test_failed_ingest_does_not_retry_storm_same_day_or_across_restarts`, `test_missing_boards_yaml_does_not_retry_storm_in_worker`, `test_partial_ingest_does_not_refetch_same_day_after_restart`), `tests/test_queue.py` (`test_poison_job_reclaimed_past_max_attempts_dead_letters`, `test_poison_job_dead_letters_with_db_now_path`), and `tests/test_worker.py` (`test_lost_lock_rolls_back_handler_writes_and_skips_unowned_batch_jobs`).
