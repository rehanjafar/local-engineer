"""Tests for stdlib trajectory extraction (SFT & DPO), failure taxonomy, and 3-layer leakage guard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from engineer import checks, dataset, manifest, models, repo, worker
from engineer.store import Store


def _init_repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    repo.git(path, "init", "-q")
    repo.git(path, "config", "core.autocrlf", "false")
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    repo.git(path, "add", ".")
    repo.git(
        path,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "Init",
    )
    return repo.revision(path)


class TestDatasetExtractionAndLeakage(unittest.TestCase):
    def test_extracts_sft_and_dpo_pairs_with_taxonomy_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            base = _init_repo(
                project,
                {
                    "tempconv.py": "def c_to_f(c: float) -> float:\n    return c * 9 / 5 - 32\n",
                    "test_tempconv.py": (
                        "import unittest\nfrom tempconv import c_to_f\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_boiling(self):\n"
                        "        self.assertAlmostEqual(c_to_f(100), 212.0)\n"
                        "        self.assertAlmostEqual(c_to_f(0), 32.0)\n"
                    ),
                },
            )
            state_dir = tmp_path / "state"
            store = Store(state_dir)
            store.register("tempconv", project, [[sys.executable, "-m", "unittest", "-v"]], checks.LOCAL_BACKEND)
            task_id = store.enqueue(
                "tempconv",
                base,
                "Fix c_to_f in tempconv.py to add 32 instead of subtracting 32.",
                "edit",
                "qwen2.5-coder:7b",
                0,
                None,
                ["tempconv.py"],
            )

            call_idx = 0

            def generator(model: str, system: str, payload: dict[str, Any]) -> models.GenerationResult:
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    # Attempt 1: bad anchor -> diff_context_mismatch
                    data = {
                        "summary": "Bad anchor attempt",
                        "changes": [{"path": "tempconv.py", "old": "NON_EXISTENT", "new": "x"}],
                    }
                elif call_idx == 2:
                    # Attempt 2: valid patch, wrong math -> test_assertion_failure
                    data = {
                        "summary": "Wrong constant",
                        "changes": [{"path": "tempconv.py", "old": "return c * 9 / 5 - 32", "new": "return c * 9 / 5 + 30"}],
                    }
                else:
                    # Attempt 3 (repair 1): correct fix!
                    data = {
                        "summary": "Fix Fahrenheit offset",
                        "changes": [{"path": "tempconv.py", "old": "return c * 9 / 5 - 32", "new": "return c * 9 / 5 + 32"}],
                    }
                return models.GenerationResult(
                    data=data,
                    model=model,
                    prompt_eval_count=180,
                    eval_count=60,
                    prompt_eval_duration_ns=120_000_000,
                    load_duration_ns=50_000_000,
                    eval_duration_ns=1_000_000_000,
                    total_duration_ns=1_200_000_000,
                )

            result = worker.run(
                store,
                task_id,
                loader=lambda: {"qwen2.5-coder:7b": {"digest": "sha256:qwen7b"}},
                generator=generator,
                max_repairs=2,
            )
            assert result is not None
            self.assertEqual(result["status"], "verified")
            self.assertEqual(result["telemetry"]["ttft_ms"], 120.0)
            self.assertEqual(result["telemetry"]["cold_ttft_ms"], 170.0)
            if os.name == "posix":
                self.assertIsNotNone(result["telemetry"]["peak_rss_mb"])

            # Duplicate the manifest to verify deterministic SHA256 deduplication.
            orig_manifest = state_dir / "manifests" / result["manifest"]
            dup_dir = tmp_path / "extra_manifests"
            dup_dir.mkdir()
            (dup_dir / "copy.manifest.json").write_bytes(orig_manifest.read_bytes())

            out_dir = tmp_path / "dataset"
            card = dataset.build_dataset(out_dir, manifests_dirs=[dup_dir], store_dir=state_dir)
            self.assertEqual(card["sft_count"], 1)
            self.assertEqual(card["deduplicated_sft"], 1)
            self.assertEqual(card["dpo_count"], 2)
            self.assertEqual(card["deduplicated_dpo"], 2)
            self.assertEqual(card["repair_turn_distribution"], {"1": 1})
            self.assertGreaterEqual(card["failure_taxonomy"]["diff_context_mismatch"], 1)
            self.assertGreaterEqual(card["failure_taxonomy"]["test_assertion_failure"], 1)

            sft_lines = (out_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines()
            dpo_lines = (out_dir / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sft_lines), 1)
            self.assertEqual(len(dpo_lines), 2)
            sft_obj = json.loads(sft_lines[0])
            self.assertEqual([m["role"] for m in sft_obj["messages"]], ["system", "user", "assistant"])
            dpo_types = {json.loads(line)["error_type"] for line in dpo_lines}
            self.assertEqual(dpo_types, {"diff_context_mismatch", "test_assertion_failure"})

            # Verify CLI subcommand runs cleanly too.
            cli_out = tmp_path / "cli_dataset"
            env = {**os.environ, "ENGINEER_HOME": str(state_dir)}
            repo_root = Path(__file__).resolve().parents[1]
            run = subprocess.run(
                [sys.executable, "-B", "-m", "engineer", "dataset", "build", "--out", str(cli_out)],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            )
            cli_card = json.loads(run.stdout)
            self.assertEqual(cli_card["sft_count"], 1)
            self.assertEqual(cli_card["dpo_count"], 2)

    def test_three_layer_leakage_guard_catches_ast_renames_and_survives_syntax_errors(self) -> None:
        heldout_src = (
            "def lower_bound(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n"
        )
        heldout_js = (
            "export function normalizeSlug(rawText) {\n"
            "  return rawText.trim().toLowerCase().replace(/\\s+/g, '-');\n"
            "}\n"
        )
        fp_py = dataset.build_heldout_fingerprint(
            "held-binary-search",
            "Fix lower_bound in search.py to return the first index where elements are at least target.",
            {"search.py": heldout_src},
        )
        fp_js = dataset.build_heldout_fingerprint(
            "held-js-slug",
            "Fix normalizeSlug in slug.js to trim whitespace and join runs with hyphens.",
            {"slug.js": heldout_js},
        )
        guard = dataset.LeakageGuard([fp_py, fp_js])

        # 1. Exact ID match.
        leaked, reason = guard.check(task_id="held-binary-search", objective="unrelated", sources={})
        self.assertTrue(leaked)
        self.assertEqual(reason, "exact_id")

        # 2. Renamed Python clone -> caught by alpha-normalized AST structural hash!
        renamed_clone = (
            "def bisect_first(arr: list[int], needle: int) -> int:\n"
            "    '''Added docstring to try hiding clone.'''\n"
            "    left, right = 0, len(arr)\n"
            "    while left < right:\n"
            "        center = (left + right) // 2\n"
            "        if arr[center] < needle:\n"
            "            left = center + 1\n"
            "        else:\n"
            "            right = center\n"
            "    return left\n"
        )
        leaked, reason = guard.check(
            task_id="train-clone-01",
            objective="Completely rewritten prompt description",
            sources={"finder.py": renamed_clone},
        )
        self.assertTrue(leaked)
        self.assertEqual(reason, "ast_structural_hash")

        # 3. Malformed Python with SyntaxError -> safely falls back to token 4-gram Jaccard without crashing!
        malformed_py = (
            "def bisect_first(arr: list[int], needle: int) -> int:\n"
            "    left, right = 0, len(arr)\n"
            "    while left < right:\n"
            "        center = (left + right) // 2\n"
            "        if arr[center] < needle:\n"
            "            left = center + 1\n"
            "        else:\n"
            "            right = center\n"
            "    return left\n"
            "    :::\n"
        )
        leaked, reason = guard.check(
            task_id="train-syntax-err",
            objective="Different wording entirely",
            sources={"broken.py": malformed_py},
        )
        self.assertIsNone(dataset.ast_structural_signature(malformed_py))
        self.assertTrue(leaked)
        self.assertEqual(reason, "token_shingle_fallback")

        # 4. Non-.py file (JavaScript) -> skips ast.parse and catches renamed JS clone via token fallback!
        renamed_js = (
            "export function makeSlug(inputStr) {\n"
            "  return inputStr.trim().toLowerCase().replace(/\\s+/g, '-');\n"
            "}\n"
        )
        leaked, reason = guard.check(
            task_id="train-js-clone",
            objective="Unrelated JS objective",
            sources={"util.mjs": renamed_js},
        )
        self.assertTrue(leaked)
        self.assertEqual(reason, "token_shingle_fallback")

        # 5. Prompt similarity match (>= 0.65 word 5-gram Jaccard).
        leaked, reason = guard.check(
            task_id="train-prompt-leak",
            objective="Fix lower_bound in search.py to return the first index where elements are at least target!",
            sources={"other.py": "def noop():\n    return 1\n"},
        )
        self.assertTrue(leaked)
        self.assertIn(reason, {"exact_objective_hash", "prompt_similarity"})

        # 6. Genuine novel task passes all 3 layers cleanly!
        clean_src = (
            "def roman_to_int(s: str) -> int:\n"
            "    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100}\n"
            "    total = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        v = vals[ch]\n"
            "        total += -v if i + 1 < len(s) and v < vals[s[i + 1]] else v\n"
            "    return total\n"
        )
        leaked, reason = guard.check(
            task_id="train-roman",
            objective="Fix roman_to_int in roman.py to subtract smaller numerals preceding larger ones.",
            sources={"roman.py": clean_src},
        )
        self.assertFalse(leaked)
        self.assertIsNone(reason)

    def test_build_dataset_excludes_leaked_manifest_and_audits_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mdir = tmp_path / "manifests"
            mdir.mkdir()
            leaked_payload = {
                "objective": "Fix lower_bound in search.py",
                "repository": {
                    "sources": {
                        "search.py": {
                            "text": (
                                "def lower_bound(nums: list[int], target: int) -> int:\n"
                                "    lo, hi = 0, len(nums)\n"
                                "    while lo < hi:\n"
                                "        mid = (lo + hi) // 2\n"
                                "        if nums[mid] < target:\n"
                                "            lo = mid + 1\n"
                                "        else:\n"
                                "            hi = mid\n"
                                "    return lo\n"
                            )
                        }
                    }
                },
            }
            leaked_manifest = {
                "schema_version": manifest.MANIFEST_SCHEMA_VERSION,
                "task_id": "leaked-run-001",
                "project": "demo",
                "mode": "edit",
                "base_commit": "a" * 40,
                "objective": "Different prompt text entirely",
                "outcome": {"status": "verified", "patch_sha256": "b" * 64, "repair_iterations": 0},
                "trajectory": {
                    "system_prompt": "sys",
                    "task_prompt": json.dumps(leaked_payload),
                    "final_response": {"summary": "fix", "changes": []},
                    "attempts": [],
                },
            }
            (mdir / "leaked.manifest.json").write_text(json.dumps(leaked_manifest), encoding="utf-8")
            fp = dataset.build_heldout_fingerprint(
                "algo-lower-bound",
                "Heldout lower_bound prompt",
                {"search.py": leaked_payload["repository"]["sources"]["search.py"]["text"]},
            )
            card = dataset.build_dataset(
                tmp_path / "out",
                manifests_dirs=[mdir],
                heldout_fingerprints=[fp],
            )
            self.assertEqual(card["sft_count"], 0)
            self.assertEqual(card["leakage_audit"]["excluded_total"], 1)


if __name__ == "__main__":
    unittest.main()
