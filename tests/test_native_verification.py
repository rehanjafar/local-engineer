"""Exercise the native macOS verifier with an actual subprocess."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

from engineer import macos, repo, worker


@unittest.skipUnless(sys.platform == "darwin" and macos.SANDBOX.is_file(),
                     "requires macOS sandbox-exec")
class NativeVerification(unittest.TestCase):
    def test_native_checks_distinguish_pinned_baseline_and_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            repo.git(project, "init", "-q")
            buggy = "def total(a, b):\n    return a - b\n"
            fixed = "def total(a, b):\n    return a + b\n"
            (project / "maths.py").write_text(buggy, encoding="utf-8")
            host_file = root / "host.txt"
            host_file.write_text("not in snapshot", encoding="utf-8")
            (project / "test_maths.py").write_text(
                "import os, pathlib, unittest\n"
                "from maths import total\n"
                "class TestMaths(unittest.TestCase):\n"
                "    def test_total(self):\n"
                "        self.assertEqual(total(21, 46), 67)\n"
                "    def test_scratch_and_checkout(self):\n"
                "        scratch = pathlib.Path(os.environ['TMPDIR']) / 'ok'\n"
                "        scratch.write_text('writable')\n"
                "        self.assertEqual(scratch.read_text(), 'writable')\n"
                "        with self.assertRaises(PermissionError):\n"
                "            pathlib.Path('maths.py').write_text('should not change')\n"
                "        with self.assertRaises(PermissionError):\n"
                f"            pathlib.Path({json.dumps(str(host_file))}).read_text()\n",
                encoding="utf-8",
            )
            repo.git(project, "add", ".")
            repo.git(project, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                     "commit", "-qm", "Add fixture")
            base = repo.revision(project)
            (project / "maths.py").write_text("# uncommitted work\n", encoding="utf-8")
            patch, result = worker.assess(project, base, {"maths.py": fixed},
                                          [["python3", "-m", "unittest", "-v"]], macos.BACKEND)
            self.assertEqual(result["status"], "passed", result)
            self.assertEqual(result["baseline"][0]["exit"], 1, result)
            self.assertIn("AssertionError: -25 != 67", result["baseline"][0]["output"])
            self.assertEqual(result["checks"][0]["exit"], 0, result)
            self.assertIn("Ran 2 tests", result["checks"][0]["output"])
            self.assertIn(b"+    return a + b", patch)
            self.assertEqual((project / "maths.py").read_text(), "# uncommitted work\n")
