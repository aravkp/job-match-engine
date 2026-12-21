# Phase 6 Report: Profiles, Feedback, and Privacy

Scope covered by Tasks T24–T25 on branch `autopilot/build` (unattended run without a real frozen `eval/private/corpus.parquet` snapshot, real `eval/queries.yaml` 75-query set, or 10-day round-2 grades in `eval/qrels.csv`; real-corpus cold-start, simulated-feedback, and self-agreement numbers stay `TBD`).

## Exit Checks (PRD.md §8 Phase 6)

### 1. Cold-start slices and simulated-feedback results in the table
- **Built and verified offline:**
  - `POST /v1/feedback`, `profile/feedback.py`, and `GET /v1/recommendations` implement `click`/`save`/`dismiss`/`apply`/`unsave` recording (`kind`, `search_id`, `rank`), L2-normalized embedding shift `normalise(base + 0.75 * mean(saved, applied) - 0.15 * mean(dismissed))` with weights in `config/limits.yaml`, and profile-only ranking through `SearchService.search` with zero LLM imports ([tests/test_feedback_and_recommendations.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_feedback_and_recommendations.py)).
  - Web job cards and `/recommendations` provide POST-only Save/Unsave/Dismiss actions working with HTMX and without JavaScript ([src/jobmatch/api/routes/web.py](file:///Users/aravkapoor/job-match-engine-autopilot/src/jobmatch/api/routes/web.py), [src/jobmatch/api/web/templates/partials/card_feedback.html](file:///Users/aravkapoor/job-match-engine-autopilot/src/jobmatch/api/web/templates/partials/card_feedback.html)).
  - [eval/retrieval.py](file:///Users/aravkapoor/job-match-engine-autopilot/eval/retrieval.py) and [eval/report.py](file:///Users/aravkapoor/job-match-engine-autopilot/eval/report.py) compute and print the three cold-start slices (`Query only (no profile)`, `Form profile (no feedback)`, `Profile + feedback (simulation)`), the simulated-feedback comparison (`without_shift` vs `with_shift`, page-1 grade-3 saved, grade-0 dismissed, page-1 items removed in both arms, explicitly called a simulation), and dev-only weight tuning (`tune_feedback_weights`).
  - **Smoke corpus (`SYNTHETIC`, made-up postings & fake lexical reranker, dev split):** verified in `make eval-smoke`, [tests/test_eval_report.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_eval_report.py), and [tests/test_eval_personalisation.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_eval_personalisation.py) (every output line prefixed `[SYNTHETIC]`, plumbing check only).
  - **Real-corpus numbers:** `TBD` (`make eval` on the real frozen dev snapshot has not been run yet).
- **needs the author:** Follow [autopilot/RELEASE-QUEUE.md](file:///Users/aravkapoor/job-match-engine-autopilot/autopilot/RELEASE-QUEUE.md) Phase 6 steps 1 and 3: expand `eval/queries.yaml` by hand to 75 queries (20 dev, 55 test) without adding new postings to the frozen corpus, label the new pools into `eval/qrels.csv`, optionally tune `feedback.positive_weight`/`negative_weight` on `dev` only, and run `make eval` (plus one milestone `make eval-test`).

### 2. A test proves resume text appears in no table, log line or outbound request
- **Verified:**
  - `test_resume_sentinel_reaches_no_table_no_log_line_and_no_outbound_request` in [tests/test_profile_api.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_profile_api.py) plants `ResumeSentinelQX7731` in resume PDF and pasted text, exercises valid and malformed uploads, profile saves, `/v1/search`, `/v1/recommendations`, `POST /v1/feedback`, and `/profile` + `/recommendations` web pages, and proves the sentinel never appears in any database table (scanned as text and hex bytes across every public table), any captured DEBUG log line, any response body, or any outbound HTTP/socket request.
  - Full account erasure (`DELETE /v1/me`), full JSON export (`GET /v1/me/export`), and batched inactivity purge (`accounts.inactive_purge_days: 180`) are verified against Postgres `pg_constraint` cascade checks in [tests/test_accounts.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_accounts.py).

### 3. Self-agreement (weighted kappa) is reported
- **Built and verified offline:**
  - `linear_weighted_kappa` and `compute_regrade_kappa` in [eval/stats.py](file:///Users/aravkapoor/job-match-engine-autopilot/eval/stats.py) match a hand-computed example (`51/61`) and report the 10-day blind-regrade instruction when no round-2 rows exist ([tests/test_eval_stats.py](file:///Users/aravkapoor/job-match-engine-autopilot/tests/test_eval_stats.py)); `eval/report.py` prints `Self-agreement (round 1 vs round 2)` in `make eval` / `make eval-smoke`.
  - **Real-corpus kappa:** `TBD`.
- **needs the author:** Follow [autopilot/RELEASE-QUEUE.md](file:///Users/aravkapoor/job-match-engine-autopilot/autopilot/RELEASE-QUEUE.md) Phase 6 step 2: after at least 10 days, blind-regrade a random 10% (`python -m eval.label_app --mode regrade`) and run `make eval` to record your real linear-weighted kappa (aim for `>= 0.60`; if `< 0.50`, tighten labelling rules and regrade).

## What Is Uncertain
1. **Whether the starting shift weights (`0.75` positive, `0.15` negative) help on real queries:** On real user-like persona queries with graded human judgments, feedback shift could help nDCG@10 on remaining postings, have no detectable difference, or over-pull toward a single saved company/title; this is `TBD` until the real dev simulated-feedback eval runs.
2. **Real self-agreement after 10 days:** Whether the round-1 vs round-2 linear-weighted kappa reaches the `0.60` target in `docs/LABELLING.md`, or reveals edge-case rules to tighten (e.g. partial skill matches or ambiguous remote postings), is `TBD`.
3. **Hard vs soft profile constraints in `/v1/recommendations`:** `GET /v1/recommendations` currently passes `Filters()` so profile fields act as soft signals (query text + adjusted vector + reasons) rather than hard SQL filters; real users with strict `apply_from` or salary floors may prefer `apply_from` enforced as a hard filter.

## Three Questions an Interviewer Might Ask
1. **Why remove page-1 postings from both arms (and from remaining `qrels`) in the simulated-feedback evaluation?**
   - If you left saved grade-3 postings from page 1 in the candidate pool, the feedback-shifted vector would trivially pull those exact saved postings back to rank 1, measuring memorization rather than generalization to unseen jobs. Removing all page-1 items from both the `without_shift` and `with_shift` candidate lists—and from `remaining_qrels` so ideal DCG reflects only unseen postings—measures whether feedback improves ranking on *new* postings.
2. **Why store `base_embedding` and `adjusted_embedding` separately on `profiles` and clear both whenever the profile changes?**
   - Keeping `base_embedding` separate lets `POST /v1/feedback` recompute `normalise(base + w_pos * mean(saved, applied) - w_neg * mean(dismissed))` incrementally from stored `posting_embeddings` without re-running the ONNX query encoder on every click or save, while clearing both on profile save guarantees a stale vector from an old profile is never used.
3. **Why report linear-weighted Cohen's kappa instead of unweighted accuracy or unweighted kappa on relevance grades?**
   - Relevance grades `0–3` are ordinal: confusing grade 2 (Good) with grade 3 (Ideal) is a minor calibration difference, whereas confusing grade 0 (Wrong/blocked) with grade 3 (Ideal) is a severe error. Linear-weighted kappa penalizes disagreements in proportion to `|grade_1 - grade_2| / 3` and corrects for chance agreement across marginal grade frequencies.
