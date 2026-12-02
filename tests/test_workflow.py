import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from engineer import portable, repo, worker
from engineer.store import Store


class Workflow(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "example"
        subprocess.run(["git", "init", "-q", str(self.project)], check=True)
        (self.project / "maths.py").write_text("def total(a, b):\n    return a - b\n")
        repo.git(self.project, "add", "maths.py")
        repo.git(self.project, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "commit", "-qm", "Add fixture")
        self.base = repo.revision(self.project)
        self.store = Store(self.root / "state")
        self.store.register("demo", self.project, [], None)

    def queue(self, mode="edit", depends=None):
        return self.store.enqueue("demo", self.base, "Fix total", mode, None, 0, depends)

    @staticmethod
    def loader():
        return {"mimo-v2.6:9b": {"digest": "fixture"}}

    @staticmethod
    def generator(*args):
        return {"summary": "Use addition in maths.py",
                "changes": [{"path": "maths.py", "content": "def total(a, b):\n    return a + b\n"}]}

    def test_recoverable_patch_handoff(self):
        source = self.project / "maths.py"
        source.write_text("# user's unsaved Git changes\n")
        job = self.queue()
        self.assertEqual(self.queue(), job)
        result = worker.run(self.store, job, loader=self.loader, generator=self.generator)
        self.assertEqual(result["status"], "review")
        self.assertEqual(source.read_text(), "# user's unsaved Git changes\n")
        artifact = self.store.home / "patches" / result["patch"]
        self.assertIn(b"+    return a + b", artifact.read_bytes())

        archive = portable.export(self.store, self.root / "handoff.zip")
        restored = Store(portable.restore(archive, self.root / "other-host"))
        self.assertEqual(restored.project("demo")["path"], "")
        self.assertEqual((restored.home / "patches" / result["patch"]).read_bytes(), artifact.read_bytes())

    def test_rejects_model_writing_outside_project(self):
        job = self.queue()
        def response(*args):
            return {"summary": "invalid", "changes": [{"path": "../escape.py", "content": "x = 1"}]}
        result = worker.run(self.store, job, loader=self.loader, generator=response)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse((self.root / "escape.py").exists())

    def test_restarted_worker_rejects_old_task_result(self):
        job = self.queue()
        abandoned = self.store.claim(job)
        self.store.recover(job, force=True)
        owner = self.store.claim(job)
        self.store.finish(abandoned, "verified", {})
        self.assertEqual(self.store.tasks(job)[0]["status"], "running")
        self.store.finish(owner, "failed", {})
        follow_up = self.queue("inspect", depends=job)
        self.assertIsNone(self.store.claim(follow_up))

    def test_failed_check_cannot_pass(self):
        job = self.queue()
        with patch("engineer.worker.checks.verify", return_value={"status": "failed", "checks": [{"exit": 1}]}):
            result = worker.run(self.store, job, loader=self.loader, generator=self.generator)
        self.assertEqual(result["status"], "failed")
        self.assertTrue((self.store.home / "patches" / result["patch"]).exists())

    def test_repairs_failed_patch_using_check_output(self):
        job = self.queue()
        attempted = []
        def response(_, __, payload):
            attempted.append(payload)
            if "check_failures" in payload:
                return self.generator()
            return {"summary": "First attempt", "changes": [
                {"path": "maths.py", "content": "def total(a, b):\n    return a * b\n"}]}
        failed = {"status": "failed", "checks": [{"index": 0, "exit": 1, "output": "expected sum"}]}
        passed = {"status": "passed", "checks": [{"index": 0, "exit": 0, "output": "OK"}]}
        with patch("engineer.worker.checks.verify", side_effect=[failed, passed]):
            result = worker.run(self.store, job, loader=self.loader, generator=response)
        self.assertEqual(attempted[1]["check_failures"][0]["output"], "expected sum")
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["first_attempt_verification"], failed)
        path = self.store.home / "patches" / result["patch"]
        self.assertIn(b"+    return a + b", path.read_bytes())

    def test_rejects_corrupted_checkpoint(self):
        path = self.root / "bad.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("state.sqlite3", b"corrupted")
            z.writestr("manifest.json", json.dumps({"version": 1, "files": {"state.sqlite3": "wrong"}}))
        restore = self.root / "restore"
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            portable.restore(path, restore)
        self.assertFalse(restore.exists())


if __name__ == "__main__":
    unittest.main()
