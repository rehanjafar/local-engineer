# Local Engineer Ablation Study (`suite v3.0` · `heldout-test`)

> Controlled mock ablation exercising the full Git snapshot, patch validation, isolated unittest, and self-healing repair loop.

- **Mode:** `mock` | **Split:** `heldout-test` (12 tasks) | **Backend:** `local-isolated` | **Temperature:** `0.0` | **Seed:** `42`

## Headline Comparison

| Arm | Model | 1st-Try pass@1 | Post-Repair pass@1 | Repair Recovery | Patch Apply | TTFT (ms) | Decode (tok/s) | Latency p50 / p95 | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (0-repair)** | `mock-coder-7b:q4_K_M` | 41.7% | **41.7%** (5/12) | 0.0% | 100.0% | 145.0 | 65.0 | 0.60s / 0.66s | 32.0 MB |
| **Base + Repair (k=2)** | `mock-coder-7b:q4_K_M` | 41.7% | **75.0%** (9/12) | 57.1% | 100.0% | 145.0 | 65.0 | 0.67s / 0.97s | 32.2 MB |
| **LoRA Fine-Tuned + Repair (k=2)** | `mock-lora-7b:v1` | 75.0% | **100.0%** (12/12) | 100.0% | 100.0% | 135.0 | 65.0 | 0.62s / 0.99s | 32.2 MB |

## Pass@1 by Category

| Arm | algorithms | bugfix | multi-hunk-refactor | systems-concurrency |
|---|---:|---:|---:|---:|
| **Base (0-repair)** | 33.3% | 66.7% | 33.3% | 33.3% |
| **Base + Repair (k=2)** | 66.7% | 100.0% | 66.7% | 66.7% |
| **LoRA Fine-Tuned + Repair (k=2)** | 100.0% | 100.0% | 100.0% | 100.0% |

## Error Taxonomy Breakdown (Unresolved Failures)

| Arm | schema_error | diff_context_mismatch | test_assertion_failure | timeout | runtime_error |
|---|---:|---:|---:|---:|---:|
| **Base (0-repair)** | 0 | 0 | 7 | 0 | 0 |
| **Base + Repair (k=2)** | 0 | 0 | 3 | 0 | 0 |
| **LoRA Fine-Tuned + Repair (k=2)** | 0 | 0 | 0 | 0 | 0 |
