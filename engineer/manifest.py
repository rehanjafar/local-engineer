"""Structured run manifests and deterministic replay for Local Engineer."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from . import checks, models, repo

MANIFEST_SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = frozenset({1, 2})


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_manifest(
    *,
    task: Mapping[str, Any],
    base_commit: str,
    focus: Sequence[str],
    system_prompt: str | None,
    payload: Mapping[str, Any] | None,
    retrieval: str | None,
    context_sources: Sequence[str],
    model_tag: str | None,
    model_digest: str | None,
    model_details: Mapping[str, Any] | None,
    ollama_version: str | None,
    temperature: float,
    seed: int | None,
    num_ctx: int,
    num_predict: int,
    max_repairs: int,
    allow_tests: bool,
    check_backend: str | None,
    status: str,
    patch_file: str | None,
    patch_bytes: bytes | None,
    files: Sequence[str],
    patch_apply_ok: bool | None,
    schema_attempts: int | None,
    repair_iterations: int | None,
    repair_history: Sequence[Mapping[str, Any]],
    verification: Mapping[str, Any] | None,
    telemetry: Mapping[str, Any] | None,
    seconds: float,
    error: str | None = None,
    trajectory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    diff_text = patch_bytes.decode("utf-8", errors="replace") if patch_bytes is not None else None
    patch_sha256 = repo.digest(patch_bytes) if patch_bytes is not None else None
    checks_summary: dict[str, Any] | None = None
    if verification:
        checks_summary = {
            "status": verification.get("status"),
            "backend": verification.get("backend") or check_backend,
            "image": verification.get("image"),
            "baseline_exits": [c.get("exit") for c in verification.get("baseline", []) if isinstance(c, dict)],
            "candidate_exits": [c.get("exit") for c in verification.get("checks", []) if isinstance(c, dict)],
        }
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "task_id": str(task["id"]),
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "project": str(task["project"]),
        "mode": str(task["mode"]),
        "base_commit": base_commit,
        "objective": str(task["objective"]),
        "objective_sha256": canonical_hash(str(task["objective"])),
        "focus": list(focus),
        "prompt": {
            "system_sha256": canonical_hash(system_prompt) if system_prompt is not None else None,
            "payload_sha256": canonical_hash(payload) if payload is not None else None,
            "retrieval": retrieval,
            "context_sources": list(context_sources),
        },
        "model": {
            "tag": model_tag,
            "digest": model_digest,
            "details": dict(model_details) if model_details else {},
            "ollama_version": ollama_version,
        },
        "inference": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "max_repairs": max_repairs,
            "allow_tests": allow_tests,
        },
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "git_version": repo.git_version(),
            "check_backend": check_backend,
        },
        "outcome": {
            "status": status,
            "patch_file": patch_file,
            "patch_sha256": patch_sha256,
            "diff": diff_text,
            "files": list(files),
            "patch_apply_ok": patch_apply_ok,
            "schema_attempts": schema_attempts,
            "repair_iterations": repair_iterations,
            "repair_history": [dict(item) for item in repair_history],
            "checks": checks_summary,
            "telemetry": dict(telemetry) if telemetry else {},
            "seconds": seconds,
            "error": error,
        },
        **({"trajectory": dict(trajectory)} if trajectory is not None else {}),
    }


def save_manifest(store_home: Path, filename: str, data: Mapping[str, Any]) -> tuple[Path, str]:
    manifests_dir = store_home / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = manifests_dir / filename
    raw = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    temp = target.with_name(f".{target.name}.{uuid4().hex}.partial")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(temp, flags, 0o600), "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target, repo.digest(raw)


def load_manifest(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    raw = path.read_bytes()
    actual_sha = repo.digest(raw)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Manifest checksum mismatch: {path.name}")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict) or parsed.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported or invalid run manifest: {path}")
    return parsed


def _apply_patch_to_snapshot(root: Path, base: str, patch_bytes: bytes, scratch: Path) -> dict[str, str]:
    """Apply a recorded unified diff cleanly against base in an isolated temp repo and extract edited files."""
    stage_dir = scratch / "replay-apply"
    stage_dir.mkdir()
    repo.attach_history(root, base, stage_dir)
    repo.git_with_input(stage_dir, patch_bytes, "apply", "--cached", "--check", "-")
    repo.git_with_input(stage_dir, patch_bytes, "apply", "--cached", "-")
    changed = repo.git(stage_dir, "diff", "--cached", "--name-only", base, "--").decode("utf-8").splitlines()
    edits: dict[str, str] = {}
    for rel in changed:
        if not rel:
            continue
        blob = repo.git(stage_dir, "show", f":{rel}")
        edits[rel] = blob.decode("utf-8")
    return edits


def replay_checks(
    manifest: Mapping[str, Any],
    repo_root: str | Path,
    *,
    contracts: Sequence[Sequence[str]],
    backend: str | None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Deterministically re-validate a manifest's patch and replay its verification checks against base_commit."""
    root = Path(repo_root).resolve(strict=True)
    base = str(manifest["base_commit"])
    # Verify pinned base commit is present in this repository.
    repo.git(root, "cat-file", "-e", f"{base}^{{commit}}")

    outcome = manifest.get("outcome", {})
    diff_text = outcome.get("diff")
    recorded_sha = outcome.get("patch_sha256")
    recorded_checks = outcome.get("checks") or {}

    with TemporaryDirectory(prefix="engineer-replay-") as temp:
        temp_path = Path(temp)
        edits: dict[str, str] = {}
        patch_apply_ok: bool | None = None
        patch_sha_match: bool | None = None

        if isinstance(diff_text, str) and diff_text:
            patch_bytes = diff_text.encode("utf-8")
            patch_sha_match = repo.digest(patch_bytes) == recorded_sha
            if not patch_sha_match:
                raise ValueError("Recorded diff does not match manifest patch_sha256")
            edits = _apply_patch_to_snapshot(root, base, patch_bytes, temp_path)
            patch_apply_ok = True

        verification = checks.verify(root, base, edits, contracts, backend, temp_path, timeout=timeout)

    replayed_baseline_exits = [
        c.get("exit") for c in verification.get("baseline", []) if isinstance(c, dict)
    ]
    replayed_candidate_exits = [
        c.get("exit") for c in verification.get("checks", []) if isinstance(c, dict)
    ]
    recorded_baseline_exits = recorded_checks.get("baseline_exits", [])
    recorded_candidate_exits = recorded_checks.get("candidate_exits", [])

    checks_match = (
        verification.get("status") == recorded_checks.get("status")
        and replayed_baseline_exits == recorded_baseline_exits
        and replayed_candidate_exits == recorded_candidate_exits
    )
    return {
        "replay_mode": "checks",
        "task_id": manifest.get("task_id"),
        "base_commit": base,
        "patch_sha_match": patch_sha_match,
        "patch_apply_ok": patch_apply_ok,
        "recorded_status": recorded_checks.get("status"),
        "replayed_status": verification.get("status"),
        "recorded_candidate_exits": recorded_candidate_exits,
        "replayed_candidate_exits": replayed_candidate_exits,
        "deterministic_match": bool(checks_match and (patch_sha_match is not False)),
        "verification": verification,
    }


def replay_inference(
    manifest: Mapping[str, Any],
    repo_root: str | Path,
    *,
    contracts: Sequence[Sequence[str]],
    backend: str | None,
    loader: Callable[[], dict[str, dict[str, Any]]] = models.installed,
    generator: Callable[..., Any] = models.generate,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Re-execute inference from a manifest with identical pinned options and compare output hashes."""
    from . import worker
    from .store import Store

    root = Path(repo_root).resolve(strict=True)
    base = str(manifest["base_commit"])
    repo.git(root, "cat-file", "-e", f"{base}^{{commit}}")

    model_meta = manifest.get("model", {})
    inference = manifest.get("inference", {})
    recorded_outcome = manifest.get("outcome", {})
    recorded_tag = model_meta.get("tag")
    recorded_digest = model_meta.get("digest")

    with TemporaryDirectory(prefix="engineer-replay-state-") as temp:
        replay_store = Store(Path(temp) / "state")
        replay_store.register("replay", root, contracts, backend)
        task_id = replay_store.enqueue(
            "replay",
            base,
            str(manifest["objective"]),
            str(manifest["mode"]),
            recorded_tag,
            0,
            None,
            list(manifest.get("focus", [])),
        )
        replayed = worker.run(
            replay_store,
            task_id,
            loader=loader,
            generator=generator,
            max_repairs=int(inference.get("max_repairs", worker.DEFAULT_MAX_REPAIRS)),
            temperature=float(inference.get("temperature", models.DEFAULT_TEMPERATURE)),
            seed=inference.get("seed", models.DEFAULT_SEED),
            allow_tests=bool(inference.get("allow_tests", False)),
            check_timeout=timeout,
        )
        if replayed is None:
            raise ValueError("Replay worker could not claim replay task")

    replayed_digest = replayed.get("model_digest")
    replayed_sha = replayed.get("sha256")
    recorded_sha = recorded_outcome.get("patch_sha256")

    warnings: list[str] = []
    digest_match = recorded_digest == replayed_digest
    if not digest_match:
        warnings.append(
            f"Model digest drifted: recorded={recorded_digest!r}, current={replayed_digest!r}"
        )

    return {
        "replay_mode": "inference",
        "task_id": manifest.get("task_id"),
        "base_commit": base,
        "model": replayed.get("model"),
        "model_digest_match": digest_match,
        "recorded_status": recorded_outcome.get("status"),
        "replayed_status": replayed.get("status"),
        "recorded_patch_sha256": recorded_sha,
        "replayed_patch_sha256": replayed_sha,
        "patch_exact_match": recorded_sha == replayed_sha,
        "status_match": recorded_outcome.get("status") == replayed.get("status"),
        "warnings": warnings,
        "replayed_result": replayed,
    }
