"""Apple Silicon MLX LoRA fine-tuning pipeline tuned for 18 GB M3 Pro unified memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "qwen25_coder_7b_m3pro.yaml"

_PARAM_BILLIONS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
_TRAIN_LOSS_RE = re.compile(r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+)")
_VAL_LOSS_RE = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)")


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "none", "~"}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML/JSON training config without requiring PyYAML on CPU-only CI hosts."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Training config must be a mapping")
        return parsed
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError("Training config must be a mapping")
        return dict(loaded)
    except ImportError:
        pass

    # Minimal deterministic 2-level YAML mapping parser for stdlib-only environments.
    result: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, sep, val = stripped.strip().partition(":")
        if not sep:
            continue
        key = key.strip()
        val = val.strip()
        if indent == 0:
            if not val:
                section: dict[str, Any] = {}
                result[key] = section
                current_section = section
            else:
                result[key] = _parse_scalar(val)
                current_section = None
        elif current_section is not None:
            current_section[key] = _parse_scalar(val)
    return result


def _infer_param_billions(model_id: str) -> float:
    match = _PARAM_BILLIONS_RE.search(model_id)
    if match:
        return float(match.group(1))
    return 7.0


def _infer_bytes_per_param(model_id: str) -> float:
    lower = model_id.lower()
    if "4bit" in lower or "q4" in lower:
        return 0.56  # 4-bit weights + group-64 fp16 scales/biases
    if "8bit" in lower or "q8" in lower:
        return 1.06
    return 2.0  # fp16/bf16


def estimate_peak_memory_gb(config: Mapping[str, Any]) -> dict[str, Any]:
    """Estimate Apple Silicon Metal unified memory footprint for a LoRA config."""
    model_id = str(config.get("model", "Qwen/Qwen2.5-Coder-7B-Instruct-4bit"))
    params_b = _infer_param_billions(model_id)
    bpp = _infer_bytes_per_param(model_id)

    lora_params = config.get("lora_parameters") if isinstance(config.get("lora_parameters"), Mapping) else {}
    rank = int(lora_params.get("rank", 8))
    num_layers = int(config.get("num_layers", 16))
    batch_size = int(config.get("batch_size", 1))
    max_seq = int(config.get("max_seq_length", 2048))
    grad_ckpt = bool(config.get("grad_checkpoint", True))
    budget_gb = float(config.get("memory_budget_gb", 12.0))
    unified_gb = float(config.get("unified_memory_gb", 18.0))

    weights_gb = round(params_b * bpp, 2)
    # Approximate hidden dimension from model size (3B ~ 2048, 7B ~ 3584, 14B ~ 5120).
    hidden_dim = 2048 if params_b <= 3.5 else 3584 if params_b <= 9.0 else 5120
    # 4 attention + 3 MLP projections per layer -> ~14 * hidden_dim * rank trainable params/layer.
    trainable_params = num_layers * 14 * hidden_dim * rank
    # fp16 adapter weights (2B) + fp16 grads (2B) + fp32 AdamW m/v (8B) = 12 bytes/param.
    lora_optimizer_gb = round((trainable_params * 12) / (1024**3), 3)

    # Activation footprint scales linearly with batch_size * max_seq; gradient checkpointing cuts ~3.8x.
    base_act_gb = (batch_size * (max_seq / 2048.0) * (hidden_dim / 3584.0)) * (2.2 if grad_ckpt else 8.4)
    activations_gb = round(base_act_gb, 2)
    workspace_gb = round(1.0 + 0.07 * params_b, 2)
    peak_gb = round(weights_gb + lora_optimizer_gb + activations_gb + workspace_gb, 2)

    return {
        "model": model_id,
        "estimated_params_b": params_b,
        "weights_gb": weights_gb,
        "lora_optimizer_gb": lora_optimizer_gb,
        "activations_gb": activations_gb,
        "workspace_gb": workspace_gb,
        "estimated_peak_gb": peak_gb,
        "memory_budget_gb": budget_gb,
        "unified_memory_gb": unified_gb,
        "headroom_gb": round(unified_gb - peak_gb, 2),
        "fits_budget": peak_gb <= budget_gb,
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare_mlx_splits(
    sft_jsonl: Path,
    work_dir: Path,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert engineer sft.jsonl into deterministic train.jsonl / valid.jsonl for mlx-lm."""
    if not sft_jsonl.is_file():
        raise ValueError(f"SFT dataset not found: {sft_jsonl}")
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be strictly between 0.0 and 0.5")

    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(sft_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Invalid SFT chat record at line {lineno}")
        rows.append({"messages": messages})

    if len(rows) < 2:
        raise ValueError("At least 2 SFT examples are required to create train/valid splits")

    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    shuffled = [rows[i] for i in indices]

    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    if val_count >= len(shuffled):
        val_count = 1
    valid_rows = shuffled[:val_count]
    train_rows = shuffled[val_count:]

    work_dir.mkdir(parents=True, exist_ok=True)
    train_path = work_dir / "train.jsonl"
    valid_path = work_dir / "valid.jsonl"
    train_bytes = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in train_rows).encode("utf-8")
    valid_bytes = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in valid_rows).encode("utf-8")
    train_path.write_bytes(train_bytes)
    valid_path.write_bytes(valid_bytes)

    return {
        "data_dir": str(work_dir),
        "total_samples": len(rows),
        "train_samples": len(train_rows),
        "valid_samples": len(valid_rows),
        "train_sha256": _sha256_bytes(train_bytes),
        "valid_sha256": _sha256_bytes(valid_bytes),
        "seed": seed,
    }


def _dump_mlx_config(config: Mapping[str, Any], data_dir: Path, adapter_dir: Path) -> str:
    """Emit a clean MLX-LM YAML config file using stdlib formatting."""
    lora_params = config.get("lora_parameters") if isinstance(config.get("lora_parameters"), Mapping) else {}
    lr_sched = config.get("lr_schedule") if isinstance(config.get("lr_schedule"), Mapping) else {}
    iters = int(config.get("iters", 300))
    warmup = int(lr_sched.get("warmup", max(1, iters // 10)))
    warmup_init = float(lr_sched.get("warmup_init", 1e-6))
    lr = float(config.get("learning_rate", 1e-4))
    lines = [
        f'model: {json.dumps(str(config["model"]))}',
        "train: true",
        f'data: {json.dumps(str(data_dir))}',
        f'fine_tune_type: {json.dumps(str(config.get("fine_tune_type", "lora")))}',
        f'num_layers: {int(config.get("num_layers", 16))}',
        f'batch_size: {int(config.get("batch_size", 1))}',
        f'grad_accumulation_steps: {int(config.get("grad_accumulation_steps", 8))}',
        f'iters: {iters}',
        f'val_batches: {int(config.get("val_batches", 25))}',
        f'learning_rate: {lr}',
        f'steps_per_report: {int(config.get("steps_per_report", 10))}',
        f'steps_per_eval: {int(config.get("steps_per_eval", 25))}',
        f'save_every: {int(config.get("save_every", 50))}',
        f'max_seq_length: {int(config.get("max_seq_length", 2048))}',
        f'grad_checkpoint: {"true" if config.get("grad_checkpoint", True) else "false"}',
        f'mask_prompt: {"true" if config.get("mask_prompt", True) else "false"}',
        f'seed: {int(config.get("seed", 42))}',
        f'adapter_path: {json.dumps(str(adapter_dir))}',
        "lora_parameters:",
        f'  rank: {int(lora_params.get("rank", 8))}',
        f'  alpha: {float(lora_params.get("alpha", 16.0))}',
        f'  dropout: {float(lora_params.get("dropout", 0.05))}',
        f'  scale: {float(lora_params.get("scale", 2.0))}',
        "lr_schedule:",
        f'  name: {json.dumps(str(lr_sched.get("name", "cosine_decay")))}',
        f"  warmup: {warmup}",
        f"  warmup_init: {warmup_init}",
        "  arguments:",
        f"    - {lr}",
        f"    - {iters}",
        f"    - {lr * 0.1}",
    ]
    return "\n".join(lines) + "\n"


def parse_mlx_log(log_text: str) -> dict[str, Any]:
    """Extract train/validation loss curves and best validation step from mlx-lm output."""
    train_curve = [
        {"iter": int(m.group(1)), "loss": float(m.group(2))} for m in _TRAIN_LOSS_RE.finditer(log_text)
    ]
    val_curve = [
        {"iter": int(m.group(1)), "loss": float(m.group(2))} for m in _VAL_LOSS_RE.finditer(log_text)
    ]
    best_val = min(val_curve, key=lambda item: item["loss"]) if val_curve else None
    return {
        "train_points": len(train_curve),
        "val_points": len(val_curve),
        "final_train_loss": train_curve[-1]["loss"] if train_curve else None,
        "best_val": best_val,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }


def run_training(
    *,
    config_path: Path,
    sft_jsonl: Path,
    output_dir: Path,
    model_override: str | None = None,
    iters_override: int | None = None,
    seed_override: int | None = None,
    val_ratio: float = 0.15,
    allow_over_budget: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    if model_override:
        config["model"] = model_override
    if iters_override is not None:
        config["iters"] = iters_override
    if seed_override is not None:
        config["seed"] = seed_override

    mem = estimate_peak_memory_gb(config)
    if not mem["fits_budget"] and not allow_over_budget:
        raise ValueError(
            f"Estimated peak memory {mem['estimated_peak_gb']} GB exceeds budget "
            f"{mem['memory_budget_gb']} GB for {mem['model']}. Reduce rank/max_seq_length, "
            "enable grad_checkpoint, or pass --model Qwen/Qwen2.5-Coder-3B-Instruct-4bit."
        )

    output_dir = output_dir.resolve()
    data_dir = output_dir / "mlx_data"
    adapter_dir = output_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    splits = prepare_mlx_splits(sft_jsonl, data_dir, val_ratio=val_ratio, seed=seed)

    mlx_cfg_text = _dump_mlx_config(config, data_dir, adapter_dir)
    mlx_cfg_path = output_dir / "resolved_mlx_config.yaml"
    mlx_cfg_path.write_text(mlx_cfg_text, encoding="utf-8")
    cfg_sha = _sha256_bytes(mlx_cfg_text.encode("utf-8"))

    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(mlx_cfg_path)]
    dataset_card_path = sft_jsonl.parent / "dataset_card.json"
    dataset_card_sha: str | None = None
    heldout_sha: str | None = None
    if dataset_card_path.is_file():
        card_bytes = dataset_card_path.read_bytes()
        dataset_card_sha = _sha256_bytes(card_bytes)
        try:
            card_obj = json.loads(card_bytes.decode("utf-8"))
            heldout_sha = card_obj.get("leakage_audit", {}).get("heldout_registry_sha256")
        except ValueError:
            pass

    metrics: dict[str, Any] = {}
    status = "dry_run"
    if not dry_run:
        try:
            import mlx_lm  # type: ignore[import-untyped]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "mlx-lm is not installed. Install optional ML dependencies on Apple Silicon via: "
                "pip install -e '.[ml]'"
            ) from exc
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        (output_dir / "train.log").write_text(combined_log, encoding="utf-8")
        metrics = parse_mlx_log(combined_log)
        if proc.returncode != 0:
            raise RuntimeError(f"mlx_lm lora exited with code {proc.returncode}:\n{combined_log[-2000:]}")
        status = "completed"

    summary: dict[str, Any] = {
        "status": status,
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "config_path": str(config_path),
        "resolved_config_path": str(mlx_cfg_path),
        "resolved_config_sha256": cfg_sha,
        "model": config["model"],
        "ollama_base_tag": config.get("ollama_base_tag"),
        "adapter_dir": str(adapter_dir),
        "dataset_card_sha256": dataset_card_sha,
        "heldout_registry_sha256": heldout_sha,
        "memory_estimate": mem,
        "splits": splits,
        "command": cmd,
        "metrics": metrics,
    }
    (output_dir / "training_run.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to M3 Pro LoRA YAML config")
    cli.add_argument("--sft", type=Path, required=True, help="Path to leakage-checked sft.jsonl")
    cli.add_argument("--out", type=Path, required=True, help="Output directory for splits, adapters, and logs")
    cli.add_argument("--model", help="Override Hugging Face / MLX model ID (e.g. 3B fallback)")
    cli.add_argument("--iters", type=int, help="Override training iterations")
    cli.add_argument("--seed", type=int, help="Override deterministic seed")
    cli.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction (default 0.15)")
    cli.add_argument("--allow-over-budget", action="store_true", help="Proceed even if estimate exceeds memory_budget_gb")
    cli.add_argument("--dry-run", action="store_true", help="Validate config, memory budget, and splits without training")
    args = cli.parse_args(argv)
    result = run_training(
        config_path=args.config,
        sft_jsonl=args.sft,
        output_dir=args.out,
        model_override=args.model,
        iters_override=args.iters,
        seed_override=args.seed,
        val_ratio=args.val_ratio,
        allow_over_budget=args.allow_over_budget,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
