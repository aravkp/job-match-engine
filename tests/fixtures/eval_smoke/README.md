# SYNTHETIC Smoke Evaluation Corpus

**Everything in this directory is SYNTHETIC made-up test data.**

- **Postings (`postings.jsonl`)**: 200 made-up postings from fictional companies (`Examplecorp`, `Acme Labs`, etc.) generated deterministically by `generate.py` with fixed seed `20261220`.
- **Queries (`queries.yaml`)**: 12 made-up queries (8 `dev`, 4 `test`) covering personas, adhoc searches, and hard traps.
- **Grades (`qrels.csv`)**: Relevance grades (`0..3`) **come strictly from how `generate.py` constructed each posting** (planted ideal matches, soft mismatches, and planted traps such as C#/.NET for a C++ query, embedded C++ for a non-embedded C++ query, and US-only remote for an India-based job seeker). They **never** come from human judgment or an LLM.
- **Baseline (`baseline.json`)**: SYNTHETIC dev-split baseline generated from this made-up smoke corpus via `jobmatch eval baseline --smoke --out tests/fixtures/eval_smoke/baseline.json` for the CI smoke gate. It is **not** the author's baseline (`eval/baseline.json`).

## Rules

1. Never copy these files into `eval/` (`eval/queries.yaml`, `eval/qrels.csv`, or `eval/private/`).
2. Never report any number measured on this corpus as a real evaluation result. Every table or output computed on it must be clearly labelled `SYNTHETIC`.
3. Never commit `.parquet` files into git (build smoke Parquet snapshots into a temporary directory via `build_smoke_snapshot()`).
4. Re-running `uv run python -m tests.fixtures.eval_smoke.generate` must rebuild `postings.jsonl`, `queries.yaml`, and `qrels.csv` byte-for-byte identically.
