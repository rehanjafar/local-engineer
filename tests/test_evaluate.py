"""Tests for the MLE evaluation harness, leaderboard metrics, and CLI eval mode."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from engineer import evaluate


class TestEvaluateHarness(unittest.TestCase):
    def test_mock_benchmark_runs_end_to_end_and_computes_metrics(self) -> None:
        core = evaluate.select_fixtures(names=evaluate.CORE_FIXTURE_NAMES)
        report = evaluate.run_benchmark(
            [],
            fixtures=core,
            mock=True,
            max_repairs=2,
            temperature=0.0,
            seed=42,
        )
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(len(report["config"]["tasks"]), 7)
        leaderboard = report["leaderboard"]
        self.assertEqual(len(leaderboard), 3)

        top, mid, small = leaderboard
        self.assertEqual(top["model"], "mock-frontier-9b:q8_0")
        self.assertEqual(top["pass_at_1"], 1.0)
        self.assertGreater(top["repair_gain"], 0.0)
        self.assertEqual(top["patch_apply_rate"], 1.0)
        self.assertEqual(top["avg_tokens_per_sec"], 44.0)
        self.assertEqual(top["avg_ttft_ms"], 180.0)

        self.assertEqual(mid["model"], "mock-coder-7b:q4_K_M")
        self.assertEqual(mid["passed"], 6)
        self.assertGreater(mid["repair_gain"], 0.0)
        self.assertEqual(mid["avg_tokens_per_sec"], 65.0)

        self.assertEqual(small["model"], "mock-fast-1.5b:q4_0")
        self.assertEqual(small["passed"], 3)
        self.assertLess(small["schema_compliance_rate"], 1.0)

        md = evaluate.render_markdown(report)
        self.assertIn("| Rank | Model | pass@1 |", md)
        self.assertIn("mock-frontier-9b:q8_0", md)
        self.assertIn("## Per-Task Matrix", md)

    def test_cli_eval_mock_writes_json_and_markdown_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_json = tmp_path / "report.json"
            out_md = tmp_path / "leaderboard.md"
            repo_root = Path(__file__).resolve().parents[1]
            run = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "engineer",
                    "eval",
                    "--mock",
                    "--fixture",
                    "bugfix-pricing",
                    "--fixture",
                    "systems-rate-limiter",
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
            self.assertIn("| Rank | Model | pass@1 |", run.stdout)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(data["trials"]), 6)
            self.assertEqual(out_md.read_text(encoding="utf-8"), run.stdout)


if __name__ == "__main__":
    unittest.main()
