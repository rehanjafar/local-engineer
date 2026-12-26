"""Tests for the 20-task stratified suite, inference profiling metrics, and 3-arm ablation reports."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from engineer import checks, evaluate
from ml import generate_train_tasks


class TestStratifiedEvalAndAblation(unittest.TestCase):
    def test_suite_is_20_tasks_stratified_with_valid_splits_and_solutions(self) -> None:
        self.assertEqual(len(evaluate.SUITE), 20)
        dev = evaluate.select_fixtures(split="dev")
        heldout = evaluate.select_fixtures(split="heldout-test")
        self.assertEqual(len(dev), 8)
        self.assertEqual(len(heldout), 12)
        for cat in evaluate.CATEGORIES:
            cat_all = evaluate.select_fixtures(categories=[cat])
            cat_dev = evaluate.select_fixtures(split="dev", categories=[cat])
            cat_test = evaluate.select_fixtures(split="heldout-test", categories=[cat])
            self.assertEqual(len(cat_all), 5, cat)
            self.assertEqual(len(cat_dev), 2, cat)
            self.assertEqual(len(cat_test), 3, cat)

        # Verify every single benchmark task has broken failing and solution passing.
        for item in evaluate.SUITE:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / str(item["test_name"])).write_text(str(item["test"]), encoding="utf-8")
                src = root / str(item["source"])
                src.write_text(str(item["broken"]), encoding="utf-8")
                bad = checks.execute([sys.executable, "-B", "-m", "unittest", "-v"], 15.0, cwd=root)
                self.assertNotEqual(bad["exit"], 0, f"Baseline unexpectedly passed for {item['name']}")

                src.write_text(str(item["solution"]), encoding="utf-8")
                good = checks.execute([sys.executable, "-B", "-m", "unittest", "-v"], 15.0, cwd=root)
                self.assertEqual(good["exit"], 0, f"Reference solution failed for {item['name']}: {good['output']}")

        # Confirm zero leakage between the 56 generated training tasks and all 12 heldout-test tasks!
        fps = evaluate.heldout_fingerprints()
        self.assertEqual(len(fps), 12)
        audit = generate_train_tasks.validate_no_leakage(
            generate_train_tasks.generate_tasks(),
            heldout_fingerprints=fps,
        )
        self.assertTrue(audit["clean"], audit["leaked"])

    def test_ablation_three_arms_and_cli_export(self) -> None:
        subset = evaluate.select_fixtures(
            names=["algo-lru-cache", "security-path-guard", "systems-ttl-cache", "bugfix-csv-quoting"]
        )
        report = evaluate.run_ablation(
            fixtures=subset,
            split="heldout-test",
            mock=True,
            max_repairs=2,
            temperature=0.0,
            seed=42,
        )
        self.assertEqual(report["report_type"], "ablation")
        arms = report["arms"]
        self.assertEqual(len(arms), 3)
        base0, base_rep, lora_rep = arms
        self.assertLess(base0["pass_at_1"], base_rep["pass_at_1"])
        self.assertLess(base_rep["pass_at_1"], lora_rep["pass_at_1"])
        self.assertGreater(base_rep["repair_recovery_rate"], 0.0)
        self.assertEqual(lora_rep["pass_at_1"], 1.0)
        self.assertIsNotNone(base0["avg_ttft_ms"])
        self.assertGreaterEqual(base0["p95_seconds"], base0["p50_seconds"])
        self.assertIn("test_assertion_failure", base0["error_taxonomy"])

        md = evaluate.render_ablation_markdown(report)
        self.assertIn("## Headline Comparison", md)
        self.assertIn("## Pass@1 by Category", md)
        self.assertIn("## Error Taxonomy Breakdown", md)

        # CLI smoke check for `engineer eval --ablation --mock`.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_json = tmp_path / "ablation.json"
            out_md = tmp_path / "ablation.md"
            repo_root = Path(__file__).resolve().parents[1]
            run = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "engineer",
                    "eval",
                    "--ablation",
                    "--mock",
                    "--fixture",
                    "algo-lru-cache",
                    "--fixture",
                    "security-path-guard",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            self.assertIn("Headline Comparison", run.stdout)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["arms"]), 3)
            self.assertEqual(out_md.read_text(encoding="utf-8"), run.stdout)


if __name__ == "__main__":
    unittest.main()
