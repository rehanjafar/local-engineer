"""Repeatable local model trials on disposable repositories."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import macos, repo, worker
from .store import Store

FIXTURES: list[dict[str, Any]] = [
    {
        "name": "python-total",
        "source": "maths.py",
        "broken": "def total(a, b):\n    return a - b\n",
        "test_name": "test_maths.py",
        "test": """import unittest
from maths import total

class Tests(unittest.TestCase):
    def test_sum(self):
        self.assertEqual(total(21, 46), 67)
        self.assertEqual(total(-5, 9), 4)
        self.assertEqual(total(0, 0), 0)
""",
        "check": ["python3", "-m", "unittest", "-v"],
        "objective": "Fix maths.py so total(a, b) returns their sum. Preserve its public signature.",
    },
    {
        "name": "node-slug",
        "source": "slug.mjs",
        "broken": "export function slug(text) {\n  return text.toLowerCase().replace(/ /g, '-');\n}\n",
        "test_name": "slug.test.mjs",
        "test": """import {test} from 'node:test';
import assert from 'node:assert/strict';
import {slug} from './slug.mjs';

test('trims and normalizes whitespace', () => {
  assert.equal(slug('  Maple   Court  '), 'maple-court');
  assert.equal(slug('North\\tWest'), 'north-west');
  assert.equal(slug('  '), '');
});
""",
        "check": ["node", "slug.test.mjs"],
        "objective": "Fix slug.mjs so slug(text) trims leading/trailing whitespace, lowercases, and replaces each internal run of whitespace with one hyphen. Preserve the export.",
    },
]


def trial(fixture: Mapping[str, Any], requested: str) -> dict[str, Any]:
    with TemporaryDirectory(prefix="engineer-eval-") as temp:
        root = Path(temp)
        project = root / "project"
        subprocess.run(["git", "init", "-q", str(project)], check=True, timeout=30)
        (project / str(fixture["source"])).write_text(str(fixture["broken"]), encoding="utf-8")
        (project / str(fixture["test_name"])).write_text(str(fixture["test"]), encoding="utf-8")
        repo.git(project, "add", ".")
        repo.git(
            project,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Benchmark fixture",
        )
        store = Store(root / "state")
        store.register("fixture", project, [list(fixture["check"])], macos.BACKEND)
        task_id = store.enqueue(
            "fixture",
            repo.revision(project),
            str(fixture["objective"]),
            "edit",
            requested,
            0,
            None,
            [str(fixture["source"]), str(fixture["test_name"])],
        )
        result = worker.run(store, task_id) or {"status": "blocked"}
        verification = result.get("verification", {})
        baseline = verification.get("baseline", [])
        candidate = verification.get("checks", [])
        passed = (
            result["status"] == "verified"
            and bool(baseline)
            and baseline[0]["exit"] == 1
            and result.get("files") == [fixture["source"]]
        )
        row: dict[str, Any] = {
            "fixture": fixture["name"],
            "model": requested,
            "passed": bool(passed),
            "status": result["status"],
            "seconds": result.get("seconds"),
            "baseline_exit": baseline[0]["exit"] if baseline else None,
            "candidate_exit": candidate[0]["exit"] if candidate else None,
        }
        if not passed:
            row["detail"] = (
                result.get("error")
                or verification.get("reason")
                or (candidate[0]["output"][-2000:] if candidate else result.get("summary"))
            )
        return row
