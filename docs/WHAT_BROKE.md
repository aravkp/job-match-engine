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
