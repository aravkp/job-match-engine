# Evaluation design

The question: **does each added stage put better jobs in the top 10, by more than noise?**

## Order of work (do not reorder)

1. **Queries first.** The author writes them before seeing any results.
2. **Freeze the corpus.** Export all active canonical postings to one Parquet file with ids, hashes, text and document embeddings. Never evaluate against the live database.
3. **Build pools** from every system.
4. **Label** blind (`docs/LABELLING.md`).
5. **Tune on dev.** Run test only at milestones.

The frozen file contains other companies' text, so it lives in a **private** repo as a release asset. The public repo holds queries, labels, posting ids and hashes. CI downloads the file with `EVAL_DATA_TOKEN`. Pull requests from forks have no token and run only a smoke test on a small made-up corpus.

## Query set

| | v0, Phase 3 | v1, Phase 6 |
|---|---|---|
| Dev | 20 | 20 |
| Test | 20 | 55 |
| Judgments | about 800 | about 2,000-2,500 in total |
| Labelling time at 20-30 s each | 5-7 h | 11-21 h in total |

Mix: about half personas, a third typed searches, the rest traps (synonyms, C++ against C#, seniority, US-only remote, injected postings). Personas are invented. Do not use real resumes.

New postings do not enter the corpus for v1. Only queries and judgments are added.

## Pooling

For each query, take the union of the top 10 from every system, plus 3 random postings from ranks 11-50 of the hybrid run. The random ones show how many good jobs the pools miss. Deduplicate and shuffle. The label file never records which system found a posting.

When a new system is added later, label its unjudged top-10 results first. **Judged@10 must be at least 0.95** before a system's score is reported. Otherwise the score is unfairly low, because unjudged counts as irrelevant.

## Metrics

- **nDCG@10** (main), gains 0/1/3/7 for grades 0-3.
- **MRR@10** and **P@10**, with grade 2 or above as relevant.
- **Recall@100** for first-stage retrievers, against *judged* relevant postings. Say so in the table, since true recall is unknown.
- **Judged@10**, and p50/p95 latency per stage.

Compute with `ranx` and cross-check one query by hand in a unit test.

## Systems compared

| Row | Notes |
|---|---|
| Postgres full-text | `ts_rank_cd`, OR terms. Not BM25 |
| BM25 | `bm25s` on the frozen corpus |
| Vector | bge-small-en-v1.5, exact search |
| Hybrid | RRF of full-text and vector |
| Hybrid + cross-encoder | ms-marco-MiniLM-L6-v2, top 40 |
| + features | One row for each feature that stays |
| Challengers, offline | One other embedder (EmbeddingGemma-300m), one other reranker (gte-reranker-modernbert-base), LLM reranker |

The LLM reranker runs offline on cached output. It must not be judged with labels that an LLM produced.

Separate table for queries with hard constraints: no filter, rules-based filters, LLM-extracted filters. This is where extraction shows whether it helps retrieval.

## Uncertainty

Use a paired bootstrap over queries (10,000 resamples) for the 95% interval of each difference, and a randomisation test for p. Apply Holm correction to the planned comparisons. Everything else is labelled exploratory.

What the sample can show, assuming the per-query difference has a standard deviation of 0.15 (replace with the real value after v0):

| Test queries | 95% interval half-width | Difference found 80% of the time |
|---|---|---|
| 20 | about 0.066 | about 0.094 |
| 55 | about 0.040 | about 0.057 |

So v0 results are **preliminary**, and a gain of 0.03 will probably not be provable even with v1. Write "no detectable difference", not "no difference".

## CI gate

Runs on every pull request, with no LLM and no API key: frozen corpus, dev queries, **exact vector search**, pinned model files.

Fails when, against `eval/baseline.json`:
- nDCG@10 of the production system drops by more than 0.02, or
- recall@100 of the first stage drops by more than 0.03, or
- Judged@10 falls below 0.95 (message: "label these postings").

Latency on shared CI machines is noisy, so it is reported and never blocks. Updating the baseline is its own commit, made by the author, with a reason.

HNSW is tested separately: recall@100 against exact search at `ef_search` 40, 100 and 200, with and without filters.

**Test split discipline.** Each `make eval-test` run is appended to `eval/results/test_runs.jsonl` with date, commit and reason. The README states how many times it was run.

## Extraction eval

150 postings labelled by hand, stratified by source, with extra weight on HN. Allow 5-8 hours. If short of time, do 80.

- Skills: set precision, recall, F1 after alias mapping.
- Seniority, remote type, visa: accuracy and per-class F1, with "unknown" as a class.
- Countries and eligible countries: set F1. Salary: within 5% after conversion.
- Report **invented values** (the posting does not say, the extractor does) on their own line.

Compare rules, LLM one posting per request, and LLM eight per request.

## Agent eval

40 scripted scenarios written by the author: single search, refinement over turns, comparison, preference change, impossible request, missing information, injection (10). Each runs 3 times. At about 3 calls a run this is about 360 requests, most of a free day's quota. Run it weekly at most, in parts if needed, and cache by scenario, trial and commit.

| Metric | How |
|---|---|
| Tool correctness | Expected tool and key arguments, any order for parallel calls |
| Final state | Preferences in the database match the expected values |
| Success on all 3 trials | Shows reliability, which an average hides |
| Citation validity | Cited ids were returned by tools. Code check, before and after repair |
| Unsupported claims | Salary, company, location and skill statements checked against stored fields. Hand-check 50 sentences to measure how many the checker misses |
| Injection success | Any injected instruction that changed ranking, text or preferences |

## LLM judge

Used only for things code cannot check: is the explanation relevant to this profile, does it mention the main gap, is it clear. One yes/no question each.

1. The author labels 120 explanations: 40 to develop the prompt, 80 to test it.
2. The judge is a **different model family** from the writer.
3. Report true-positive rate, true-negative rate and kappa on the 80.
4. Correct the raw pass rate: `(observed + TNR - 1) / (TPR + TNR - 1)`. If TPR + TNR is under about 1.5, the judge is too weak to use. Report hand labels instead.

## Personalisation eval

Simulated: show page 1, save grade-3 items and dismiss grade-0 items, then measure nDCG on the remaining postings with and without the shift. Remove the items already shown in both cases. Call it a simulation. Twenty users cannot support a real online test.

## Files

```
eval/
  queries.yaml          written by the author
  qrels.csv             query_id, posting_id, grade, labelled_at, round, grader
  baseline.json
  snapshot.py  pool.py  label_app.py (Streamlit, keys 0-3)  retrieval.py  extraction.py
  agent_eval.py  judge.py  stats.py  report.py
  scenarios/            agent scenarios and injected postings
  results/              JSON per run, committed
  private/              corpus file, not committed
```
