# Local Engineer

**Local-first AI software engineering CLI** for running local Ollama coding models against isolated Git snapshots, generating `git apply --check`-validated reviewable patches, self-healing failing checks, recording deterministic SHA256 run manifests, and benchmarking local models with an MLE-grade evaluation harness.

- **Zero runtime dependencies**: Pure Python 3.11+ standard library (`dependencies = []`). No frameworks, no cloud fallback, loopback-only (`127.0.0.1`) Ollama HTTP client.
- **Zero-touch repository isolation**: Never modifies your working tree, index, branches, or `.git/worktrees`. Patches are synthesized in ephemeral Git repositories borrowing immutable objects via `.git/objects/info/alternates`.
- **Hybrid self-healing patch engine**: Supports full-file edits, multi-hunk search-and-replace, and line-number-tolerant unified diffs, automatically feeding `git apply --check` and test stderr back to the model across a bounded repair loop.
- **Deterministic provenance & replay**: Every run emits an atomic, SHA256-verified JSON manifest capturing prompt/context hashes, Ollama model tag + digest, pinned `temperature` & `seed`, base commit SHA, diff, check exits, and token throughput (`tok/s`).
- **MLE evaluation harness**: Cross-platform `eval` runner measuring `pass@1`, 1st-try pass rate, self-healing repair gain, patch apply rate, schema compliance, and `tok/s` with Markdown and JSON leaderboards.

---

## Architecture

```mermaid
flowchart LR
    CLI["CLI / Mini / Scripts<br/>(python -m engineer)"] --> Store["SQLite WAL Queue<br/>+ flock/msvcrt lock<br/>+ Claim Token Fencing"]
    Store --> Worker["Worker Pipeline<br/>(edit | inspect | check | manage)"]
    Worker --> Context["Git Snapshot Reader<br/>(ls-tree, git grep, optional embed)"]
    Worker --> Ollama["Loopback Ollama Client<br/>(127.0.0.1, JSON Schema,<br/>temp=0.0, seed=42, telemetry)"]
    Ollama --> PatchEngine["Hybrid Patch Engine<br/>(content | old/new | multi-hunk |<br/>tolerant unified diff)"]
    PatchEngine --> GitStage["Ephemeral Git Alternates Repo<br/>(hash-object + update-index +<br/>git apply --cached --check)"]
    GitStage --> Verifier["Isolated Check Runner<br/>(Docker --network=none |<br/>macOS sandbox-exec |<br/>local-isolated rlimits)"]
    Verifier -- "Non-zero / timeout stderr" --> Ollama
    Verifier --> Artifacts["Atomic Outputs<br/>patches/*.patch (0600)<br/>manifests/*.manifest.json (SHA256)"]
    Artifacts --> Replay["Deterministic Replay<br/>(engineer replay --mode checks|inference)"]
```

---

## Quickstart

### 1. Install (or run directly from checkout)

Requires **Python 3.11+** and **Git**. Local model inference requires [Ollama](https://ollama.com).

```sh
# Optional editable install with dev tools (pytest, mypy, ruff)
pip install -e ".[dev]"

# Verify local environment (Python, Git, Ollama, Docker, age)
python3 -m engineer doctor
```

Start Ollama in local-only mode and verify connectivity:

```sh
OLLAMA_NO_CLOUD=1 ollama serve
python3 -m engineer model-smoke qwen3.5:9b
```

### 2. Register a Repository, Queue a Task, and Review the Patch

```sh
# Register a repository with isolated checks (local-isolated, --native-checks, or --image <docker>)
python3 -m engineer register my-app /path/to/repo \
  --local-checks \
  --check '["python3","-m","unittest","discover","-s","tests"]'

# Queue a scoped task pinned to HEAD (dirty working trees are never mutated)
python3 -m engineer queue my-app "Fix cart subtotal rounding and validate discount bounds" \
  --focus src/pricing.py \
  --model qwen3.5:9b \
  --run

# Inspect the Markdown report and verified patch path
python3 -m engineer review <TASK_ID> --markdown

# Apply explicitly only after review
git -C /path/to/repo apply --check /path/to/task.patch
git -C /path/to/repo apply /path/to/task.patch
```

---

## Deterministic Run Manifests & Replay

Every completed task writes an atomic, SHA256-verified manifest under `$ENGINEER_HOME/manifests/<task>-<token>.manifest.json` recording:
- `base_commit`, `objective_sha256`, `prompt.system_sha256`, `prompt.payload_sha256`, `prompt.context_sources`
- `model.tag`, `model.digest`, `model.details` (family, parameter size, quantization), `model.ollama_version`
- `inference` (`temperature`, `seed`, `num_ctx`, `num_predict`, `max_repairs`, `allow_tests`)
- `outcome` (`status`, `patch_sha256`, `diff`, `patch_apply_ok`, `schema_attempts`, `repair_iterations`, `repair_history`, `checks`, `telemetry.tokens_per_sec`)

```sh
# Print the tamper-checked JSON manifest for a task
python3 -m engineer manifest <TASK_ID>

# Deterministically re-apply the recorded diff to base_commit and replay verification checks
python3 -m engineer replay <TASK_ID> --mode checks

# Re-run inference with identical pinned seed/temperature and check for model digest or patch drift
python3 -m engineer replay <TASK_ID> --mode inference
```

---

## MLE Training, Data Flywheel & Ablation Architecture

Local Engineer separates its **zero-dependency stdlib runtime (`engineer/`)** from its **optional Apple Silicon MLX training stack (`ml/`, installed via `pip install -e ".[ml]"`)**, closing the loop from isolated coding trajectories to fine-tuned Ollama adapters evaluated on held-out benchmarks:

```mermaid
flowchart LR
    Gen["56-Task Generator<br/>(ml/generate_train_tasks.py)<br/>or Real Repo Runs"] --> Worker["Worker + Self-Healing Loop<br/>(v2 Run Manifests + TTFT/RSS)"]
    Worker --> Extract["engineer dataset build<br/>(sft.jsonl + dpo.jsonl +<br/>dataset_card.json)"]
    Guard["3-Layer Leakage Guard<br/>(Exact ID/Hash · AST/Token 4-gram ·<br/>Prompt 5-gram vs 12 heldout-test)"] -. "Enforces Zero Contamination" .-> Extract
    Extract --> MLX["Apple Silicon MLX QLoRA<br/>(ml/train_lora.py · M3 Pro 18 GB)<br/>~8.2 GB peak · r=8 · grad_ckpt"]
    MLX --> Export["Ollama Adapter / GGUF Export<br/>(ml/export_ollama.py)<br/>Modelfile + export_manifest.json"]
    Export --> Ablation["engineer eval --ablation<br/>(20 Stratified Tasks: 8 dev / 12 heldout)<br/>TTFT · p50/p95 · tok/s · RSS · Taxonomy"]
```

### 1. Three-Layer Data Leakage Guard (`engineer/dataset.py`)
Every candidate trajectory exported by `engineer dataset build` (and every task generated by `ml/generate_train_tasks.py`) is checked deterministically against the 12-task `heldout-test` split:
1. **Exact ID / Hash Exclusion**: Rejects matching task IDs, normalized `objective_sha256`, and source blob SHA256s.
2. **AST Structural Fingerprint Guard (with Safe Fallback)**: Alpha-normalizes valid Python ASTs (stripping docstrings/comments and renaming variables) to catch renamed clones via structural SHA256 or AST 4-gram Jaccard (`>= 0.80`). Automatically catches `SyntaxError` and skips non-`.py` files, falling back to normalized token 4-gram Jaccard (`>= 0.80`).
3. **Prompt Shingle Guard**: Rejects normalized word 5-gram Jaccard overlap (`>= 0.65`) against any held-out benchmark objective.

```sh
# Generate and self-verify 56 leakage-checked training tasks (optional --run-ollama on M3 Pro)
python3 -m ml.generate_train_tasks --verify --out data/train_tasks.jsonl

# Extract deduplicated SFT & DPO datasets + dataset_card.json from verified v2 run manifests
python3 -m engineer dataset build --out data/flywheel_v1
```

### 2. Apple M3 Pro (18 GB Unified Memory) LoRA Training & Ollama Export
The default recipe ([ml/configs/qwen25_coder_7b_m3pro.yaml](ml/configs/qwen25_coder_7b_m3pro.yaml)) fits comfortably under the ~13.5 GB macOS Metal wired-memory ceiling with zero swap thrashing:
- **Model**: `Qwen/Qwen2.5-Coder-7B-Instruct-4bit` (~4.3 GB weights; `3B-Instruct-4bit` fallback supported via `--model`)
- **LoRA & Memory**: `rank=8`, `alpha=16`, `num_layers=16`, `batch_size=1`, `grad_accumulation_steps=8`, `max_seq_length=2048`, `grad_checkpoint=true`, `mask_prompt=true` → **~8.2 GB estimated peak unified memory**
- **Optimization**: `lr=1e-4` cosine decay with 10% warmup, `seed=42`, validation-loss tracking, and preflight budget guard

```sh
# Preflight budget & split check on any CPU host (--dry-run), or train on Apple Silicon
python3 -m ml.train_lora --sft data/flywheel_v1/sft.jsonl --out runs/qwen7b_v1 --dry-run

# Fuse MLX LoRA -> GGUF, emit pinned Modelfile + export_manifest.json, and register in Ollama
python3 -m ml.export_ollama --adapter-dir runs/qwen7b_v1/adapters --out runs/qwen7b_v1/ollama \
  --tag local-engineer-coder:v1 --dataset-card data/flywheel_v1/dataset_card.json
```

---

## MLE Evaluation & Ablation Harness (`eval`)

Evaluate local Ollama models across the **20-task stratified coding suite** (`4` categories × `5` tasks: `bugfix`, `algorithms`, `systems-concurrency`, `multi-hunk-refactor`), partitioned into `--split dev` (8 tasks) and `--split heldout-test` (12 tasks):

```sh
# Run offline 3-arm held-out ablation (Base 0-repair vs Base + Repair vs LoRA + Repair)
python3 -m engineer eval --ablation --mock --split heldout-test \
  --out-json benchmarks/ablation_report.json --out-md benchmarks/ablation_report.md

# Benchmark real installed Ollama models (base vs fine-tuned) on the held-out split
python3 -m engineer eval --ablation qwen2.5-coder:7b --finetuned-model local-engineer-coder:v1 \
  --split heldout-test --seed 42 --max-repairs 2 --out-md benchmarks/live_ablation.md
```

### Controlled 3-Arm Ablation Output (`heldout-test`, 12 tasks, `--mock`)

Generated directly by running the real Git snapshot, `git apply --check`, isolated `unittest`, and multi-iteration repair loop ([benchmarks/ablation_report.md](benchmarks/ablation_report.md), [benchmarks/ablation_report.json](benchmarks/ablation_report.json)):

| Arm | Model | 1st-Try pass@1 | Post-Repair pass@1 | Repair Recovery | Patch Apply | TTFT (ms) | Decode (tok/s) | Latency p50 / p95 | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (0-repair)** | `mock-coder-7b:q4_K_M` | 41.7% | **41.7%** (5/12) | 0.0% | 100.0% | 145.0 | 65.0 | 0.60s / 0.66s | 32.0 MB |
| **Base + Repair (k=2)** | `mock-coder-7b:q4_K_M` | 41.7% | **75.0%** (9/12) | 57.1% | 100.0% | 145.0 | 65.0 | 0.67s / 0.97s | 32.2 MB |
| **LoRA Fine-Tuned + Repair (k=2)** | `mock-lora-7b:v1` | 75.0% | **100.0%** (12/12) | 100.0% | 100.0% | 135.0 | 65.0 | 0.62s / 0.99s | 32.2 MB |

*(Legacy 7-task mock leaderboard reports remain preserved at [benchmarks/sample_leaderboard.md](benchmarks/sample_leaderboard.md) and [benchmarks/sample_report.json](benchmarks/sample_report.json).)*

---

## Isolation & Security Model

| Boundary | Enforcement Mechanism |
|---|---|
| **Git Repository Safety** | Read-only access to source repo (`GIT_OPTIONAL_LOCKS=0`, `core.hooksPath=/dev/null`, stripped `GIT_*` env). Staging occurs in `TemporaryDirectory` using `.git/objects/info/alternates` and validated via `git apply --cached --check`. |
| **Edit Scope Guardrails** | Path traversal, NUL bytes, binary blobs, escaping symlinks, lockfiles/dependency manifests, and test files (unless `--allow-tests`) are blocked before staging. |
| **Execution Sandboxing** | **Docker** (`--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=128 --memory=2g --cpus=2 --user=65534:65534`), **macOS** (`sandbox-exec` deny-default + POSIX `rlimit`), or **local-isolated** (read-only snapshot permissions, clean `HOME`/`TMPDIR`, POSIX `RLIMIT_CPU`/`RLIMIT_FSIZE`, process-group `SIGKILL` on timeout). |
| **Network Policy** | Ollama client hardcodes `http://127.0.0.1:<port>` with redirects and proxies disabled (`NoRedirect`, `ProxyHandler({})`). |
| **Crash & Signal Safety** | OS file lock (`flock`/`msvcrt`), SQLite WAL mode + token-fenced updates, atomic `fsync`+`os.replace` patch/manifest writes, and signal-shielded cleanup on `SIGINT`/`SIGTERM`. |

---

## Queue Controls, Portable Checkpoints & Companion Tools

- **Queue lifecycle**: `pause`, `resume`, `cancel`, `recover [--worker-stopped]`, `run --drain`, `run --watch`, `--depends <TASK_ID>`, `--priority N`, `--mode edit|inspect|check|manage`, `observe --watch`.
- **Recipes & project notes**: `note <project> <label> <body>`, `save-recipe <task_id> <name> <instructions>`, `recipes`.
- **Encrypted cross-host handoffs**: `checkpoint handoff.zip.age [--recipient PUBKEY] [--include-history]` and `restore handoff.zip.age /new/state [--identity key.txt]` using [age](https://github.com/FiloSottile/age), carrying verified patches and run manifests.
- **Desktop helpers**: macOS menu-bar companion (`./install-mini.command`), macOS dictation dialog (`engineer assistant`), Windows stationary launcher (`start-windows.cmd install-windows`) and scheduled worker (`install-windows-worker.ps1`).

---

## Development & Verification

```sh
ruff check engineer ml tests
mypy
pytest -v
python3 -B -m unittest discover -s tests -v
```

CI runs all checks (`ruff`, strict `mypy`, `pytest`, stdlib-only & `ml` isolation check, 56-task leakage/self-verification, and `engineer eval --ablation --mock`) on every push and pull request across Python 3.11 and 3.12 via [.github/workflows/ci.yml](.github/workflows/ci.yml), alongside zero-dependency `unittest` runs across Ubuntu, macOS, and Windows via [.github/workflows/checks.yml](.github/workflows/checks.yml).
