"""Stdlib-only trajectory dataset builder (SFT & DPO) with 3-layer data leakage guard."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import manifest as manifest_mod
from .store import Store

DATASET_SCHEMA_VERSION = 1

FAILURE_TAXONOMY_CATEGORIES = (
    "schema_error",
    "diff_context_mismatch",
    "test_assertion_failure",
    "timeout",
    "runtime_error",
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|::|\S")
_WORD_RE = re.compile(r"[a-z0-9_]+")


def classify_failure(
    stage: str,
    *,
    error: str | None = None,
    check_exits: Sequence[int | None] = (),
    timed_out: bool = False,
    output: str = "",
) -> str:
    """Deterministically map a failed attempt to the failure taxonomy."""
    err_lower = (error or "").lower()
    out_lower = output.lower()
    if timed_out or any(code is None for code in check_exits) or "timed out" in err_lower or "timed out" in out_lower:
        return "timeout"
    if stage == "parse_or_apply" or any(
        needle in err_lower
        for needle in (
            "edit anchor",
            "unified diff",
            "git apply",
            "ambiguous context",
            "no matching context",
            "applicable hunks",
            "malformed unified diff",
        )
    ):
        if any(
            needle in err_lower
            for needle in (
                "edit anchor",
                "unified diff",
                "git apply",
                "ambiguous context",
                "no matching context",
                "applicable hunks",
                "malformed unified diff",
                "old/new",
            )
        ):
            return "diff_context_mismatch"
        return "schema_error"
    if any(
        needle in err_lower
        for needle in (
            "invalid json",
            "omitted its summary",
            "expected at most",
            "expected a file replacement",
            "syntaxerror",
            "specify exactly one edit format",
            "outside the supported source scope",
            "protected check",
            "invalid or duplicate",
        )
    ):
        return "schema_error"
    if any(code is not None and code != 0 for code in check_exits) or any(
        needle in out_lower for needle in ("assertionerror", "fail:", "failed", "unittest")
    ):
        return "test_assertion_failure"
    return "runtime_error"


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_shingles(text: str, n: int = 5) -> frozenset[str]:
    words = _WORD_RE.findall(text.lower())
    if not words:
        return frozenset()
    if len(words) < n:
        return frozenset({" ".join(words)})
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def token_shingles(source: str, n: int = 4) -> frozenset[str]:
    """Language-agnostic normalized token n-gram shingles for fallback similarity detection."""
    raw_tokens = _TOKEN_RE.findall(source)
    norm_tokens: list[str] = []
    keywords = {
        "def", "class", "return", "if", "elif", "else", "for", "while", "try", "except",
        "finally", "with", "as", "import", "from", "raise", "yield", "lambda", "in",
        "not", "and", "or", "is", "None", "True", "False", "async", "await",
        "function", "const", "let", "var", "export", "switch", "case", "break",
    }
    for tok in raw_tokens:
        if tok in keywords or not (tok[0].isalpha() or tok[0] == "_"):
            norm_tokens.append(tok)
        else:
            norm_tokens.append("ID")
    if not norm_tokens:
        return frozenset()
    if len(norm_tokens) < n:
        return frozenset({" ".join(norm_tokens)})
    return frozenset(" ".join(norm_tokens[i : i + n]) for i in range(len(norm_tokens) - n + 1))


class _AlphaNormalizer(ast.NodeTransformer):
    """Strip docstrings and alpha-normalize identifiers to produce rename-invariant AST fingerprints."""

    def __init__(self) -> None:
        self._names: dict[str, str] = {}

    def _alias(self, name: str) -> str:
        if name not in self._names:
            self._names[name] = f"v{len(self._names)}"
        return self._names[name]

    @staticmethod
    def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._alias(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = self._alias(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self._alias(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._alias(node.arg)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._alias(node.id)
        return self.generic_visit(node)


def ast_structural_signature(source: str) -> tuple[str, frozenset[str]] | None:
    """Return (structural_sha256, ast_node_4grams) for valid Python code, or None on SyntaxError."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return None
    normalized = _AlphaNormalizer().visit(tree)
    dumped = ast.dump(normalized, include_attributes=False)
    struct_hash = sha256_text(dumped)
    node_types = [type(node).__name__ for node in ast.walk(normalized)]
    if len(node_types) < 4:
        shingles = frozenset({".".join(node_types)}) if node_types else frozenset()
    else:
        shingles = frozenset(".".join(node_types[i : i + 4]) for i in range(len(node_types) - 3))
    return struct_hash, shingles


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


@dataclass(frozen=True)
class HeldoutFingerprint:
    task_id: str
    objective_sha256: str
    objective_shingles: frozenset[str]
    source_sha256s: frozenset[str]
    ast_hashes: frozenset[str]
    ast_shingles: tuple[frozenset[str], ...]
    token_shingles: tuple[frozenset[str], ...]


def build_heldout_fingerprint(
    task_id: str,
    objective: str,
    sources: Mapping[str, str],
) -> HeldoutFingerprint:
    source_hashes: set[str] = set()
    ast_hashes: set[str] = set()
    ast_shingles_list: list[frozenset[str]] = []
    tok_shingles_list: list[frozenset[str]] = []
    for filename, text in sources.items():
        if not text:
            continue
        source_hashes.add(sha256_text(text.strip()))
        tok = token_shingles(text, 4)
        if tok:
            tok_shingles_list.append(tok)
        if filename.endswith(".py"):
            sig = ast_structural_signature(text)
            if sig is not None:
                ast_hashes.add(sig[0])
                if sig[1]:
                    ast_shingles_list.append(sig[1])
    return HeldoutFingerprint(
        task_id=task_id,
        objective_sha256=sha256_text(normalize_text(objective)),
        objective_shingles=prompt_shingles(objective, 5),
        source_sha256s=frozenset(source_hashes),
        ast_hashes=frozenset(ast_hashes),
        ast_shingles=tuple(ast_shingles_list),
        token_shingles=tuple(tok_shingles_list),
    )


class LeakageGuard:
    """Three-layer leakage guard preventing held-out evaluation contamination."""

    def __init__(
        self,
        fingerprints: Sequence[HeldoutFingerprint],
        *,
        ast_threshold: float = 0.80,
        token_threshold: float = 0.80,
        prompt_threshold: float = 0.65,
    ) -> None:
        self.fingerprints = list(fingerprints)
        self.ast_threshold = ast_threshold
        self.token_threshold = token_threshold
        self.prompt_threshold = prompt_threshold
        self.excluded_ids = {fp.task_id for fp in self.fingerprints}
        self.excluded_objective_hashes = {fp.objective_sha256 for fp in self.fingerprints}
        self.excluded_source_hashes = frozenset().union(*(fp.source_sha256s for fp in self.fingerprints))
        self.excluded_ast_hashes = frozenset().union(*(fp.ast_hashes for fp in self.fingerprints))

    @property
    def registry_sha256(self) -> str:
        payload = [
            {
                "task_id": fp.task_id,
                "objective_sha256": fp.objective_sha256,
                "source_sha256s": sorted(fp.source_sha256s),
                "ast_hashes": sorted(fp.ast_hashes),
            }
            for fp in sorted(self.fingerprints, key=lambda item: item.task_id)
        ]
        return manifest_mod.canonical_hash(payload)

    def check(
        self,
        *,
        task_id: str | None,
        objective: str,
        sources: Mapping[str, str],
    ) -> tuple[bool, str | None]:
        """Return (is_leaked, reason). Reason is None when the trajectory is clean."""
        if task_id and task_id in self.excluded_ids:
            return True, "exact_id"
        obj_hash = sha256_text(normalize_text(objective))
        if obj_hash in self.excluded_objective_hashes:
            return True, "exact_objective_hash"

        for text in sources.values():
            if text and sha256_text(text.strip()) in self.excluded_source_hashes:
                return True, "exact_source_hash"

        # Layer 2: AST structural fingerprint for valid Python files, token 4-gram fallback for
        # non-.py files or Python files with SyntaxError.
        for filename, text in sources.items():
            if not text or not text.strip():
                continue
            used_ast = False
            if filename.endswith(".py"):
                sig = ast_structural_signature(text)
                if sig is not None:
                    used_ast = True
                    struct_hash, cand_ast_shingles = sig
                    if struct_hash in self.excluded_ast_hashes:
                        return True, "ast_structural_hash"
                    if len(cand_ast_shingles) >= 4:
                        for fp in self.fingerprints:
                            for held_shingles in fp.ast_shingles:
                                if (
                                    len(held_shingles) >= 4
                                    and jaccard(cand_ast_shingles, held_shingles) >= self.ast_threshold
                                ):
                                    return True, "ast_shingle_similarity"
            if not used_ast:
                cand_tok = token_shingles(text, 4)
                if len(cand_tok) >= 4:
                    for fp in self.fingerprints:
                        for held_tok in fp.token_shingles:
                            if len(held_tok) >= 4 and jaccard(cand_tok, held_tok) >= self.token_threshold:
                                return True, "token_shingle_fallback"

        # Layer 3: Prompt word 5-gram Jaccard similarity.
        cand_prompt = prompt_shingles(objective, 5)
        if cand_prompt:
            for fp in self.fingerprints:
                if fp.objective_shingles and jaccard(cand_prompt, fp.objective_shingles) >= self.prompt_threshold:
                    return True, "prompt_similarity"

        return False, None


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    temp = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(temp, flags, 0o600), "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def _extract_sources_from_manifest(record: Mapping[str, Any]) -> dict[str, str]:
    """Pull source snippets from a v2 trajectory payload for leakage checking."""
    sources: dict[str, str] = {}
    traj = record.get("trajectory")
    if isinstance(traj, Mapping):
        raw_prompt = traj.get("task_prompt")
        if isinstance(raw_prompt, str) and raw_prompt.strip():
            try:
                parsed = json.loads(raw_prompt)
                repo_obj = parsed.get("repository") if isinstance(parsed, dict) else None
                src_map = repo_obj.get("sources") if isinstance(repo_obj, dict) else None
                if isinstance(src_map, dict):
                    for fname, entry in src_map.items():
                        if isinstance(fname, str) and isinstance(entry, dict) and isinstance(entry.get("text"), str):
                            sources[fname] = entry["text"]
            except ValueError:
                pass
    outcome = record.get("outcome")
    if isinstance(outcome, Mapping):
        diff_text = outcome.get("diff")
        if isinstance(diff_text, str) and diff_text.strip() and not sources:
            sources["patch.diff"] = diff_text
    return sources


def _collect_manifests(
    manifests_dirs: Sequence[Path],
    store_dir: Path | None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    dirs = list(manifests_dirs)
    if store_dir is not None:
        m_dir = store_dir / "manifests"
        if m_dir.is_dir():
            dirs.append(m_dir)
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.manifest.json")):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            try:
                records.append(manifest_mod.load_manifest(resolved))
            except (ValueError, OSError):
                continue
    # Also allow standalone v1/v2 records recovered from SQLite if manifest files were pruned.
    if store_dir is not None and (store_dir / "state.sqlite3").is_file():
        known_ids = {str(rec.get("task_id")) for rec in records}
        store = Store(store_dir)
        for row in store.tasks():
            tid = str(row["id"])
            if tid in known_ids or not row.get("result"):
                continue
            try:
                res = json.loads(row["result"])
            except ValueError:
                continue
            if not isinstance(res, dict):
                continue
            records.append(
                {
                    "schema_version": 1,
                    "task_id": tid,
                    "project": row["project"],
                    "mode": row.get("mode", "edit"),
                    "base_commit": row["base"],
                    "objective": row["objective"],
                    "focus": json.loads(row["focus"]) if isinstance(row.get("focus"), str) else [],
                    "model": {"tag": res.get("model"), "digest": res.get("model_digest")},
                    "outcome": {
                        "status": row["status"],
                        "patch_sha256": res.get("sha256"),
                        "files": res.get("files", []),
                        "repair_iterations": res.get("repair_iterations", 0),
                        "repair_history": res.get("repair_history", []),
                        "error": res.get("error"),
                    },
                }
            )
    return records


def build_dataset(
    out_dir: Path,
    *,
    manifests_dirs: Sequence[Path] = (),
    store_dir: Path | None = None,
    heldout_fingerprints: Sequence[HeldoutFingerprint] | None = None,
    extra_excluded_ids: Sequence[str] = (),
    include_v1_fallback: bool = False,
) -> dict[str, Any]:
    """Extract leakage-checked SFT and DPO JSONL datasets plus a dataset_card.json summary."""
    from . import evaluate

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fps = list(heldout_fingerprints) if heldout_fingerprints is not None else evaluate.heldout_fingerprints()
    for extra_id in extra_excluded_ids:
        fps.append(build_heldout_fingerprint(extra_id, f"__excluded_id__:{extra_id}", {}))
    guard = LeakageGuard(fps)

    records = _collect_manifests(manifests_dirs, store_dir)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    seen_sft_ids: set[str] = set()
    seen_dpo_ids: set[str] = set()
    dedup_sft = 0
    dedup_dpo = 0
    repair_turn_dist: dict[str, int] = {}
    taxonomy_counts: dict[str, int] = {cat: 0 for cat in FAILURE_TAXONOMY_CATEGORIES}
    leakage_counts: dict[str, int] = {
        "total_scanned": len(records),
        "excluded_total": 0,
        "excluded_exact_id": 0,
        "excluded_exact_hash": 0,
        "excluded_ast_match": 0,
        "excluded_token_fallback": 0,
        "excluded_prompt_similarity": 0,
        "passed_leakage_guard": 0,
    }
    skipped_non_verified = 0
    skipped_missing_trajectory = 0

    for record in records:
        if record.get("mode") != "edit":
            continue
        task_id = str(record.get("task_id", ""))
        objective = str(record.get("objective", ""))
        raw_outcome = record.get("outcome")
        outcome: Mapping[str, Any] = raw_outcome if isinstance(raw_outcome, Mapping) else {}
        raw_traj = record.get("trajectory")
        traj: Mapping[str, Any] | None = raw_traj if isinstance(raw_traj, Mapping) else None

        # Always collect failure taxonomy statistics from non-leaked attempts.
        sources = _extract_sources_from_manifest(record)
        leaked, leak_reason = guard.check(task_id=task_id, objective=objective, sources=sources)
        if leaked:
            leakage_counts["excluded_total"] += 1
            if leak_reason == "exact_id":
                leakage_counts["excluded_exact_id"] += 1
            elif leak_reason in {"exact_objective_hash", "exact_source_hash"}:
                leakage_counts["excluded_exact_hash"] += 1
            elif leak_reason in {"ast_structural_hash", "ast_shingle_similarity"}:
                leakage_counts["excluded_ast_match"] += 1
            elif leak_reason == "token_shingle_fallback":
                leakage_counts["excluded_token_fallback"] += 1
            elif leak_reason == "prompt_similarity":
                leakage_counts["excluded_prompt_similarity"] += 1
            continue
        leakage_counts["passed_leakage_guard"] += 1

        # Tally failure taxonomy across recorded attempts/repair_history.
        attempts: list[Mapping[str, Any]] = []
        if traj and isinstance(traj.get("attempts"), list):
            attempts = [a for a in traj["attempts"] if isinstance(a, Mapping)]
        elif isinstance(outcome.get("repair_history"), list):
            attempts = [a for a in outcome["repair_history"] if isinstance(a, Mapping)]

        for item in attempts:
            if item.get("passed") is True or item.get("status") == "passed":
                continue
            err_type = item.get("error_type")
            if not isinstance(err_type, str) or err_type not in taxonomy_counts:
                err_type = classify_failure(
                    str(item.get("stage", "repair")),
                    error=item.get("error_detail") or item.get("error"),
                    check_exits=item.get("check_exits", ()),
                    timed_out=bool(item.get("timed_out")),
                    output=str(item.get("error_detail") or ""),
                )
            taxonomy_counts[err_type] = taxonomy_counts.get(err_type, 0) + 1

        if outcome.get("status") != "verified":
            skipped_non_verified += 1
            continue

        system_prompt: str | None = None
        task_prompt: str | None = None
        chosen_json: str | None = None

        if traj is not None:
            raw_sys = traj.get("system_prompt")
            raw_user = traj.get("task_prompt")
            raw_final = traj.get("final_response")
            if isinstance(raw_sys, str) and isinstance(raw_user, str) and isinstance(raw_final, Mapping):
                system_prompt = raw_sys
                task_prompt = raw_user
                chosen_json = json.dumps(raw_final, sort_keys=True, ensure_ascii=True)
        elif include_v1_fallback and isinstance(outcome.get("diff"), str) and outcome["diff"].strip():
            system_prompt = "Return a JSON object with summary and unified diff."
            task_prompt = json.dumps({"objective": objective, "focus": record.get("focus", [])}, sort_keys=True)
            chosen_json = json.dumps(
                {"summary": f"Verified patch for {task_id}", "diff": outcome["diff"]},
                sort_keys=True,
                ensure_ascii=True,
            )

        if system_prompt is None or task_prompt is None or chosen_json is None:
            skipped_missing_trajectory += 1
            continue

        repair_turns = int(outcome.get("repair_iterations") or 0)
        turn_key = str(repair_turns)

        # Build SFT record with deterministic SHA256 deduplication.
        sample_id = manifest_mod.canonical_hash(
            {"system": system_prompt, "user": task_prompt, "assistant": chosen_json}
        )
        if sample_id in seen_sft_ids:
            dedup_sft += 1
        else:
            seen_sft_ids.add(sample_id)
            repair_turn_dist[turn_key] = repair_turn_dist.get(turn_key, 0) + 1
            raw_model = record.get("model")
            model_meta: Mapping[str, Any] = raw_model if isinstance(raw_model, Mapping) else {}
            sft_rows.append(
                {
                    "sample_id": sample_id,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": task_prompt},
                        {"role": "assistant", "content": chosen_json},
                    ],
                    "metadata": {
                        "task_id": task_id,
                        "project": record.get("project"),
                        "base_commit": record.get("base_commit"),
                        "model": model_meta.get("tag"),
                        "model_digest": model_meta.get("digest"),
                        "repair_turns": repair_turns,
                        "patch_sha256": outcome.get("patch_sha256"),
                    },
                }
            )

        # Build DPO preference pairs contrasting final chosen_json against each earlier failed attempt.
        for item in attempts:
            if item.get("passed") is True or item.get("status") == "passed":
                continue
            raw_rejected = item.get("response")
            if isinstance(raw_rejected, Mapping):
                rejected_str = json.dumps(raw_rejected, sort_keys=True, ensure_ascii=True)
            elif isinstance(raw_rejected, str) and raw_rejected.strip():
                rejected_str = raw_rejected.strip()
            elif isinstance(item.get("diff"), str) and item["diff"].strip():
                rejected_str = json.dumps(
                    {"summary": "failed candidate", "diff": item["diff"]}, sort_keys=True, ensure_ascii=True
                )
            else:
                continue
            if rejected_str == chosen_json:
                continue
            err_type = item.get("error_type")
            if not isinstance(err_type, str) or err_type not in taxonomy_counts:
                err_type = classify_failure(
                    str(item.get("stage", "repair")),
                    error=item.get("error_detail") or item.get("error"),
                    check_exits=item.get("check_exits", ()),
                    timed_out=bool(item.get("timed_out")),
                    output=str(item.get("error_detail") or ""),
                )
            pair_id = manifest_mod.canonical_hash(
                {"user": task_prompt, "chosen": chosen_json, "rejected": rejected_str}
            )
            if pair_id in seen_dpo_ids:
                dedup_dpo += 1
                continue
            seen_dpo_ids.add(pair_id)
            dpo_rows.append(
                {
                    "pair_id": pair_id,
                    "prompt": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": task_prompt},
                    ],
                    "chosen": chosen_json,
                    "rejected": rejected_str,
                    "error_type": err_type,
                    "metadata": {
                        "task_id": task_id,
                        "rejected_stage": item.get("stage"),
                        "rejected_attempt": item.get("attempt"),
                        "repair_turns": repair_turns,
                    },
                }
            )

    sft_text = "".join(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in sft_rows)
    dpo_text = "".join(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in dpo_rows)
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    sft_sha = _atomic_write_text(sft_path, sft_text)
    dpo_sha = _atomic_write_text(dpo_path, dpo_text)

    card: dict[str, Any] = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "sft_sha256": sft_sha,
        "dpo_sha256": dpo_sha,
        "dataset_sha256": manifest_mod.canonical_hash({"sft_sha256": sft_sha, "dpo_sha256": dpo_sha}),
        "deduplicated_sft": dedup_sft,
        "deduplicated_dpo": dedup_dpo,
        "skipped_non_verified": skipped_non_verified,
        "skipped_missing_trajectory": skipped_missing_trajectory,
        "repair_turn_distribution": dict(sorted(repair_turn_dist.items(), key=lambda kv: int(kv[0]))),
        "failure_taxonomy": taxonomy_counts,
        "leakage_audit": {
            **leakage_counts,
            "heldout_registry_sha256": guard.registry_sha256,
            "heldout_tasks_guarded": len(guard.fingerprints),
            "ast_threshold": guard.ast_threshold,
            "token_threshold": guard.token_threshold,
            "prompt_threshold": guard.prompt_threshold,
        },
    }
    card_path = out_dir / "dataset_card.json"
    _atomic_write_text(card_path, json.dumps(card, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
    return card
