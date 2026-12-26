"""Comprehensive coverage for Git isolation, hybrid patch engine, sandboxing, and repair loops."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from engineer import checks, models, repo, worker, workflows
from engineer.store import Store


def _init_git_repo(path: Path, files: dict[str, bytes]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    repo.git(path, "init", "-q")
    repo.git(path, "config", "core.autocrlf", "false")
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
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
        "Initial commit",
    )
    return repo.revision(path)


class TestHybridPatchEngine(unittest.TestCase):
    def test_unified_diff_tolerates_miscalculated_hunk_line_numbers(self) -> None:
        original = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n\ndef gamma():\n    return 3\n"
        # Intentionally wrong line numbers (99 instead of 4) and wrong counts.
        bad_header_diff = (
            "--- a/mod.py\n"
            "+++ b/mod.py\n"
            "@@ -99,1 +99,1 @@\n"
            " def beta():\n"
            "-    return 2\n"
            "+    return 20\n"
        )
        updated = repo.apply_unified_diff(original, bad_header_diff, filename="mod.py")
        self.assertIn("return 20", updated)
        self.assertIn("return 1", updated)
        self.assertIn("return 3", updated)

    def test_unified_diff_multi_hunk_and_top_level_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "repo"
            original = "a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n"
            base = _init_git_repo(project, {"vals.py": original.encode()})
            names = repo.snapshot(project, base)

            top_diff = (
                "diff --git a/vals.py b/vals.py\n"
                "--- a/vals.py\n"
                "+++ b/vals.py\n"
                "@@ -1,2 +1,2 @@\n"
                "-a = 1\n"
                "+a = 10\n"
                " b = 2\n"
                "@@ -4,2 +4,2 @@\n"
                " d = 4\n"
                "-e = 5\n"
                "+e = 50\n"
            )
            edits = repo.changes(project, base, names, {"summary": "update bounds", "diff": top_diff})
            self.assertEqual(edits["vals.py"], "a = 10\nb = 2\nc = 3\nd = 4\ne = 50\n")

    def test_multi_hunk_edits_on_truncated_long_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "repo"
            long_source = (
                "def first():\n    return 1\n"
                + ("# filler line\n" * 450)
                + "def last():\n    return 2\n"
            )
            base = _init_git_repo(project, {"big.py": long_source.encode()})
            names = repo.snapshot(project, base)
            ctx = repo.context(project, base, names, "Fix first and last", ["big.py"])
            self.assertTrue(ctx["sources"]["big.py"]["truncated"])

            edits = repo.changes(
                project,
                base,
                names,
                {
                    "summary": "fix both",
                    "changes": [
                        {
                            "path": "big.py",
                            "edits": [
                                {"old": "def first():\n    return 1", "new": "def first():\n    return 10"},
                                {"old": "def last():\n    return 2", "new": "def last():\n    return 20"},
                            ],
                        }
                    ],
                },
                ctx["sources"],
            )
            self.assertIn("return 10", edits["big.py"])
            self.assertIn("return 20", edits["big.py"])

    def test_stage_validates_git_apply_check_and_allows_trailing_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            base = _init_git_repo(project, {"app.py": b"def greet():\n    return 'hi'\n"})
            stage_dir = tmp_path / "stage"
            stage_dir.mkdir()
            # Trailing space on edited line used to crash `git diff --cached --check`.
            patch_bytes = repo.stage(
                project, base, {"app.py": "def greet():\n    return 'hello'  \n"}, stage_dir
            )
            self.assertIn(b"+    return 'hello'  \n", patch_bytes)
            repo.git_with_input(project, patch_bytes, "apply", "--check", "-")

    def test_crlf_preservation_and_binary_file_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "repo"
            crlf_content = b"def add(a, b):\r\n    return a - b\r\n"
            base = _init_git_repo(
                project,
                {"win.py": crlf_content, "data.txt": b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR"},
            )
            names = repo.snapshot(project, base)
            edits = repo.changes(
                project,
                base,
                names,
                {"changes": [{"path": "win.py", "old": "return a - b", "new": "return a + b"}]},
            )
            self.assertEqual(edits["win.py"], "def add(a, b):\r\n    return a + b\r\n")

            with self.assertRaisesRegex(ValueError, "Binary file"):
                repo.read_blob(project, base, "data.txt")


class TestGitEdgeCases(unittest.TestCase):
    def test_dirty_working_tree_and_detached_head_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "repo"
            base = _init_git_repo(project, {"a.py": b"x = 1\n", "b.py": b"y = 2\n"})
            (project / "a.py").write_text("x = 999\n", encoding="utf-8")
            repo.git(project, "checkout", "--detach", base)

            status = repo.working_tree_status(project, focus=["a.py"])
            self.assertTrue(status["detached_head"])
            self.assertTrue(status["dirty"])
            self.assertEqual(status["dirty_focus"], ["a.py"])
            self.assertTrue(any("focused files" in w for w in status["warnings"]))
            self.assertTrue(any("detached HEAD" in w for w in status["warnings"]))

    @unittest.skipUnless(os.name == "posix", "POSIX symlink test")
    def test_prepare_handles_safe_symlinks_and_rejects_escaping_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            _init_git_repo(project, {"real.py": b"x = 1\n"})
            os.symlink("real.py", project / "alias.py")
            repo.git(project, "add", "alias.py")
            repo.git(
                project,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "Add safe symlink",
            )
            base = repo.revision(project)
            target_ok = tmp_path / "snap_ok"
            warnings = checks.prepare(project, base, target_ok, allow_safe_symlinks=True)
            self.assertTrue(any("Skipped intra-repo symlink" in w for w in warnings))

            os.symlink("/etc/hosts", project / "escape.py")
            repo.git(project, "add", "escape.py")
            repo.git(
                project,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "Add escaping symlink",
            )
            bad_base = repo.revision(project)
            with self.assertRaisesRegex(ValueError, "escaping symbolic link"):
                checks.prepare(project, bad_base, tmp_path / "snap_bad", allow_safe_symlinks=True)


class TestSandboxedLocalVerifierAndExecution(unittest.TestCase):
    def test_local_isolated_backend_enforces_readonly_and_verifies_fix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "repo"
            base = _init_git_repo(
                project,
                {
                    "calc.py": b"def mul(a, b):\n    return a + b\n",
                    "test_calc.py": (
                        b"import os, pathlib, unittest\n"
                        b"from calc import mul\n"
                        b"class T(unittest.TestCase):\n"
                        b"    def test_mul(self):\n"
                        b"        self.assertEqual(mul(3, 4), 12)\n"
                        b"    def test_isolation(self):\n"
                        b"        (pathlib.Path(os.environ['TMPDIR']) / 'ok').write_text('yes')\n"
                        b"        if os.name == 'posix':\n"
                        b"            with self.assertRaises(PermissionError):\n"
                        b"                pathlib.Path('calc.py').write_text('mutated')\n"
                    ),
                },
            )
            patch_bytes, verification = worker.assess(
                project,
                base,
                {"calc.py": "def mul(a, b):\n    return a * b\n"},
                [[sys.executable, "-m", "unittest", "-v"]],
                checks.LOCAL_BACKEND,
            )
            self.assertEqual(verification["status"], "passed", verification)
            self.assertEqual(verification["backend"], checks.LOCAL_BACKEND)
            self.assertEqual(verification["baseline"][0]["exit"], 1)
            self.assertEqual(verification["checks"][0]["exit"], 0)
            self.assertIn(b"+    return a * b\n", patch_bytes)

    def test_execute_kills_timed_out_process_and_marks_timed_out(self) -> None:
        result = checks.execute([sys.executable, "-c", "import time; time.sleep(30)"], seconds=0.4)
        self.assertIsNone(result["exit"])
        self.assertTrue(result["timed_out"])
        self.assertLess(result["duration_seconds"], 10.0)

    def test_execute_preserves_head_and_tail_on_large_output(self) -> None:
        script = "print('HEADER_START'); print('x' * 30000); print('FOOTER_END')"
        result = checks.execute([sys.executable, "-c", script], seconds=10.0)
        self.assertEqual(result["exit"], 0)
        self.assertIn("HEADER_START", result["output"])
        self.assertIn("FOOTER_END", result["output"])
        self.assertIn("bytes omitted", result["output"])


class TestSelfHealingRepairLoop(unittest.TestCase):
    def test_repairs_on_non_one_exit_code_and_multi_iteration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            base = _init_git_repo(project, {"mathlib.py": b"def sq(x):\n    return x\n"})
            store = Store(tmp_path / "state")
            store.register("demo", project, [[sys.executable, "-c", "pass"]], checks.LOCAL_BACKEND)
            task_id = store.enqueue("demo", base, "Fix sq", "edit", "mock:1b", 0, None)

            call_num = 0

            def generator(model: str, system: str, payload: dict[str, Any]) -> dict[str, Any]:
                nonlocal call_num
                call_num += 1
                if call_num == 1:
                    return {
                        "summary": "bad anchor",
                        "changes": [{"path": "mathlib.py", "old": "NOPE", "new": "x"}],
                    }
                if call_num == 2:
                    return {
                        "summary": "v1",
                        "changes": [{"path": "mathlib.py", "old": "return x", "new": "return x + 1"}],
                    }
                if call_num == 3:
                    self.assertEqual(payload["check_failures"][0]["exit"], 2)
                    return {
                        "summary": "v2",
                        "changes": [{"path": "mathlib.py", "old": "return x", "new": "return x * 2"}],
                    }
                self.assertTrue(payload["check_failures"][0]["timed_out"])
                return {
                    "summary": "v3",
                    "changes": [{"path": "mathlib.py", "old": "return x", "new": "return x * x"}],
                }

            verifications = [
                {
                    "status": "failed",
                    "checks": [{"index": 0, "exit": 2, "timed_out": False, "output": "pytest collection error"}],
                },
                {
                    "status": "failed",
                    "checks": [{"index": 0, "exit": None, "timed_out": True, "output": ""}],
                },
                {
                    "status": "passed",
                    "checks": [{"index": 0, "exit": 0, "timed_out": False, "output": "OK"}],
                },
            ]
            with patch("engineer.worker.checks.verify", side_effect=verifications):
                result = worker.run(
                    store,
                    task_id,
                    loader=lambda: {"mock:1b": {"digest": "sha256:abc"}},
                    generator=generator,
                    max_repairs=3,
                )

            assert result is not None
            self.assertEqual(result["status"], "verified")
            self.assertEqual(result["schema_attempts"], 2)
            self.assertEqual(result["repair_iterations"], 2)
            self.assertTrue(result["patch_apply_ok"])
            self.assertEqual(len(result["repair_history"]), 3)
            patch_path = store.home / "patches" / result["patch"]
            self.assertIn(b"+    return x * x\n", patch_path.read_bytes())

    def test_extract_json_handles_thinking_tags_and_code_fences(self) -> None:
        raw = '<think>Let me analyze this carefully...</think>\n```json\n{"summary": "ok", "changes": []}\n```'
        parsed = models.extract_json_object(raw)
        self.assertEqual(parsed, {"summary": "ok", "changes": []})

        gen = models.GenerationResult(
            data=parsed, model="qwen3:8b", eval_count=120, eval_duration_ns=2_000_000_000
        )
        self.assertEqual(gen.tokens_per_sec, 60.0)

    def test_workflows_inspect_survives_malformed_json_and_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "broken_meta"
            _init_git_repo(
                project,
                {
                    "package.json": b"{invalid json",
                    "pyproject.toml": b"[broken = toml",
                    "app.py": b"print('ok')\n",
                },
            )
            profile = workflows.inspect(project)
            self.assertIn("Python", profile["stacks"])
            self.assertTrue(any("JSON" in note for note in profile["separate_setup"]))
            self.assertTrue(any("TOML" in note for note in profile["separate_setup"]))


if __name__ == "__main__":
    unittest.main()
