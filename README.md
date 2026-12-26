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

## MLE Evaluation Harness (`eval`)

Evaluate one or more local Ollama models across the 7-task curated coding benchmark (`bugfix-pricing`, `algo-lower-bound`, `algo-lru-cache`, `parsing-semver`, `systems-rate-limiter`, `security-path-guard`, `multihunk-normalizer`):

```sh
# Run offline mock benchmark through the real Git, patch, and isolated unittest pipeline (no Ollama needed)
python3 -m engineer eval --mock --out-json benchmarks/sample_report.json --out-md benchmarks/sample_leaderboard.md

# Benchmark real installed Ollama models and export Markdown + JSON reports
python3 -m engineer eval qwen3.5:9b qwen2.5-coder:7b --seed 42 --max-repairs 2 --out-md leaderboard.md
```

### Sample Evaluation Output (`python3 -m engineer eval --mock`)

Generated directly by running the real Git snapshot, `git apply --check`, isolated `unittest`, and multi-iteration repair pipeline against deterministic mock model profiles ([benchmarks/sample_leaderboard.md](benchmarks/sample_leaderboard.md), [benchmarks/sample_report.json](benchmarks/sample_report.json)):

| Rank | Model | pass@1 | 1st-Try | Repair Gain | Patch Apply | Schema 1st-Try | Avg Repairs | Throughput (tok/s) | Median Latency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `mock-frontier-9b:q8_0` | **100.0%** (7/7) | 85.7% | +14.3% | 100.0% | 100.0% | 0.14 | 44.0 | 0.71s |
| 2 | `mock-coder-7b:q4_K_M` | **85.7%** (6/7) | 57.1% | +28.6% | 100.0% | 100.0% | 0.43 | 65.0 | 0.70s |
| 3 | `mock-fast-1.5b:q4_0` | **42.9%** (3/7) | 42.9% | 0.0% | 100.0% | 85.7% | 0.57 | 116.0 | 0.71s |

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
ruff check engineer tests
mypy
pytest -v
```

CI runs all checks (`ruff`, strict `mypy`, `pytest`, stdlib-only import verification, and `engineer eval --mock`) on every push and pull request across Python 3.11 and 3.12 via [.github/workflows/ci.yml](.github/workflows/ci.yml).
