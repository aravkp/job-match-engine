# Rerank depth against latency

- Host: **AWS t4g.small, Linux aarch64, 2 vCPU** (Linux 7.0.0-1021-aws). The deployment VM.
- Data: **real data**, 2384 active postings; PostgreSQL 17.12 (Debian 17.12-1.pgdg13+1), pgvector 1.0.0
- Reranker: ms-marco-MiniLM-L6-v2 (ONNX, pinned revision 233902d25c44), 256 tokens per document, budget 2500 ms; encoder OnnxEncoder
- 20 made-up queries x 1 repeats per depth, after one warm-up search

| Depth | Rerank p50 ms | Rerank p95 ms | Total p50 ms | Total p95 ms | Timeouts |
|---:|---:|---:|---:|---:|---:|
| 8 | 1100.26 | 1239.2 | 1164.46 | 1588.64 | 0 |
| 16 | 2202.77 | 2316.84 | 2260.21 | 2375.2 | 0 |
| 20 | 2758.46 | 2878.96 | 2814.64 | 2936.2 | 20 |
