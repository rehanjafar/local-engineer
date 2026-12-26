# Local Engineer Evaluation Leaderboard (`suite v2.0`)

> Deterministic mock model profiles running through the real Git, patch, and isolated unittest pipeline.

- **Mode:** `mock` | **Backend:** `local-isolated` | **Temperature:** `0.0` | **Seed:** `42` | **Max Repairs:** `2`

| Rank | Model | pass@1 | 1st-Try | Repair Gain | Patch Apply | Schema 1st-Try | Avg Repairs | Throughput (tok/s) | Median Latency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `mock-frontier-9b:q8_0` | **100.0%** (7/7) | 85.7% | +14.3% | 100.0% | 100.0% | 0.14 | 44.0 | 0.71s |
| 2 | `mock-coder-7b:q4_K_M` | **85.7%** (6/7) | 57.1% | +28.6% | 100.0% | 100.0% | 0.43 | 65.0 | 0.70s |
| 3 | `mock-fast-1.5b:q4_0` | **42.9%** (3/7) | 42.9% | 0.0% | 100.0% | 85.7% | 0.57 | 116.0 | 0.71s |

## Per-Task Matrix

| Model | bugfix-pricing | algo-lower-bound | algo-lru-cache | parsing-semver | systems-rate-limiter | security-path-guard | multihunk-normalizer |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `mock-frontier-9b:q8_0` | PASS | PASS | PASS | PASS | PASS (+1r) | PASS | PASS |
| `mock-coder-7b:q4_K_M` | PASS | PASS | PASS (+1r) | PASS (+1r) | PASS | FAIL | PASS |
| `mock-fast-1.5b:q4_0` | PASS | PASS | FAIL | FAIL | FAIL | FAIL | PASS |
