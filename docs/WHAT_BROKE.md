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

### NUL byte in an error crash-looped the worker; one bad day moved the schedule to midnight (2026-12-16)
- **Symptom:** (1) A handler raising `ValueError('bad model output: \x00')` made every `Worker.run` cycle crash with psycopg `DataError`; the poison job stayed `queued` with `attempts = 0` and no delay, and the healthy job queued behind it never ran. (2) After a success on Dec 14 and a `partial` run each day after, the ingest ran at 01:17 on Dec 15 and then at 00:00 UTC every day.
- **Cause:** (1) `format_job_error` kept `\x00`, which Postgres text rejects, so `fail_job` raised; the exception escaped and `run_once`'s `finally` released the job with `attempts - 1`, refunding the attempt. (2) `is_due` compared only the last *success* date with the latest slot's date, so a slot that was attempted but not fully successful counted as missed just after midnight.
- **Fix:** (1) Control and surrogate characters become spaces before storing; a failed failure-write retries with fixed text, and if that fails too the job stays locked and is excluded from the shutdown release. (2) Catch-up keys on the latest attempt; `trigger_ingest(only_if=...)` re-checks under the advisory lock (DECISIONS #24, #25).
- **Prevented by:** `tests/test_worker.py` (`test_unstorable_error_text_still_retries_and_dead_letters_without_blocking_kind`, `test_failure_that_cannot_be_recorded_is_not_refunded`, `test_fallback_error_text_is_recorded_when_first_write_fails`), `tests/test_queue.py` (`test_format_job_error_is_always_storable`, `test_release_worker_jobs_skips_excluded_ids`), `tests/test_scheduler.py` (`test_attempted_but_unsuccessful_day_keeps_configured_time`, `test_unsuccessful_day_then_missed_day_still_catches_up_at_once`, `test_only_if_is_rechecked_under_the_advisory_lock`).

### "₹50,000 p.m." read as ₹50,000 a year; "work from anywhere in the US" read as worldwide (2026-12-16)
- **Symptom:** (1) `extract_salary` turned `₹50,000 p.m.` into 50,000 INR a year with original text `₹50,000`, and `₹12-18 l.p.a.` kept only `₹12-18 l`. (2) `Work from anywhere in the US.` and `Remote, anywhere in the US` gave `eligible_countries = ['*']`, so a US-only job matched every country. (3) `Backend Engineer - Remote - India` gave no eligible countries.
- **Cause:** (1) The scale and period patterns ended in `\b`. After a token ending in `.`, a space or end of text is not a word boundary, so `p.m.` never matched and the amount fell through to the "five figures means annual" fallback. (2) The "anywhere" patterns did not look at what followed. (3) Only the last ` - ` segment of a title was read, so `India` was never seen together with `Remote`.
- **Fix:** `(?!\w)` replaces the trailing `\b` in those patterns. "Anywhere" means `*` only when no place follows it (or the place is "the world"), and "work/live/based anywhere in X" is read as X. A title is read from its `Remote` segment to the end. Clause capture lets the dots in `U.S.` / `U.K.` through.
- **Prevented by:** rows in `tests/test_extraction_rules.py::test_extract_salary_table` (`p.m.`, `l.p.a.`, `p.a.`, `p.w.`) and `::test_extract_locations_and_eligibility` (scoped anywhere, travel text, `U.S.`, title tails).
