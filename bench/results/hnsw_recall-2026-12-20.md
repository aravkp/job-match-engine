# HNSW recall@100 against exact search

- Data: **made-up data (SYNTHETIC)**, 1376 searchable rows (2000 postings in total). Not a result about the real corpus.
- Database: jobmatch, PostgreSQL 18.3 (Postgres.app), pgvector 0.8.1
- Host: local Darwin arm64, 8 logical cores
- Queries: 20 made-up searches, encoder OnnxEncoder, iterative_scan=strict_order
- Filter: remote_types=[onsite], include_unknown=False (matches 27% of rows)
- Approximate side: production vector query with posting_embeddings_m1_hnsw forced (enable_seqscan, enable_sort = off); every plan checked for the index
- Exact baseline: ORDER BY distance + 0.0 (no HNSW index can serve it; checked by EXPLAIN in tests)

| ef_search | Filter | Mean recall@100 | Min recall@100 |
|---:|---|---:|---:|
| 40 | none | 0.8600 | 0.0000 |
| 100 | none | 0.9510 | 0.7400 |
| 200 | none | 0.9805 | 0.8400 |
| 40 | ~25% | 0.8900 | 0.2600 |
| 100 | ~25% | 0.9580 | 0.7800 |
| 200 | ~25% | 0.9760 | 0.8000 |
