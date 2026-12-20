# Rerank depth against latency

- Host: **local Darwin arm64, 8 logical cores** (Darwin 27.0.0). Not the deployment VM.
- Data: **made-up data (SYNTHETIC)**, 1376 active postings; PostgreSQL 18.3 (Postgres.app), pgvector 0.8.1
- Reranker: ms-marco-MiniLM-L6-v2 (ONNX, pinned revision 233902d25c44), 256 tokens per document, budget 2500 ms; encoder OnnxEncoder
- 20 made-up queries x 3 repeats per depth, after one warm-up search

| Depth | Rerank p50 ms | Rerank p95 ms | Total p50 ms | Total p95 ms | Timeouts |
|---:|---:|---:|---:|---:|---:|
| 10 | 90.57 | 100.81 | 110.53 | 121.25 | 0 |
| 20 | 199.33 | 223.76 | 220.35 | 244.87 | 0 |
| 40 | 447.85 | 501.16 | 471.56 | 524.7 | 0 |
