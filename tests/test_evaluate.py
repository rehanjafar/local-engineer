"""Tests for the MLE evaluation harness, leaderboard metrics, and CLI eval mode."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from engineer import evaluate


def test_mock_benchmark_runs_end_to_end_and_computes_metrics() -> None:
    report = evaluate.run_benchmark(
        [],
        mock=True,
        max_repairs=2,
        temperature=0.0,
        seed=42,
    )
    assert report["mode"] == "mock"
    assert len(report["config"]["tasks"]) == len(evaluate.SUITE)
    leaderboard = report["leaderboard"]
    assert len(leaderboard) == 3

    # Sorted by pass@1 descending.
    top, mid, small = leaderboard
    assert top["model"] == "mock-frontier-9b:q8_0"
    assert top["pass_at_1"] == 1.0
    assert top["repair_gain"] > 0.0
    assert top["patch_apply_rate"] == 1.0
    assert top["avg_tokens_per_sec"] == 44.0

    assert mid["model"] == "mock-coder-7b:q4_K_M"
    assert mid["passed"] == 6
    assert mid["repair_gain"] > 0.0
    assert mid["avg_tokens_per_sec"] == 65.0

    assert small["model"] == "mock-fast-1.5b:q4_0"
    assert small["passed"] == 3
    assert small["schema_compliance_rate"] < 1.0

    md = evaluate.render_markdown(report)
    assert "| Rank | Model | pass@1 |" in md
    assert "mock-frontier-9b:q8_0" in md
    assert "## Per-Task Matrix" in md


def test_cli_eval_mock_writes_json_and_markdown_reports(tmp_path: Path) -> None:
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
    assert "| Rank | Model | pass@1 |" in run.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["trials"]) == 6
    assert out_md.read_text(encoding="utf-8") == run.stdout
