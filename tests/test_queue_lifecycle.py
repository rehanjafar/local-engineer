"""CLI-level queue and recovery tests; never uses the user's state or repositories."""

from contextlib import contextmanager
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from test_cli import local_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = "queue-fixture:latest"


class QueueLifecycle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="engineer-lifecycle-")
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        self.env = {**os.environ, "ENGINEER_HOME": str(work / "state"), "ENGINEER_SEMANTIC": "0"}
        self.project = work / "project"
        self.project.mkdir()
        (self.project / "demo.py").write_text("value = 1\n", encoding="utf-8")
        git = ["git", "-C", str(self.project)]
        subprocess.check_call([*git, "init", "-q"])
        subprocess.check_call([*git, "add", "demo.py"])
        subprocess.check_call([*git, "-c", "commit.gpgsign=false", "-c", "user.name=Fixture",
                               "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Add demo"])
        self.cli("register", "demo", str(self.project))

    def cli(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "engineer", *args],
            cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, code, (result.stdout, result.stderr))
        return json.loads(result.stdout) if code == 0 and result.stdout else result

    def queue(self, objective, *extra):
        return self.cli("queue", "demo", objective, *extra)["id"]

    def test_pause_resume_cancel_and_dependency_feedback(self):
        parent = self.queue("Verify a disposable sample", "--mode", "check")
        child = self.queue("Follow up", "--mode", "check", "--depends", parent)
        self.assertIn(f"waiting for prerequisite {parent} (queued)", self.cli("run", child, code=2).stderr)
        self.assertEqual(self.cli("pause", parent)["status"], "paused")
        self.assertEqual(self.cli("pause", parent)["status"], "paused")
        self.assertIn("Use resume first", self.cli("run", parent, code=2).stderr)
        duplicate = self.cli("queue", "demo", "Verify a disposable sample", "--mode", "check")
        self.assertEqual(duplicate, {"id": parent, "status": "paused"})
        self.assertEqual(self.cli("status", parent)[0]["status"], "paused")
        self.assertEqual(self.cli("resume", parent)["status"], "queued")
        self.assertEqual(self.cli("cancel", parent)["status"], "cancelled")
        self.assertIn("Cannot resume a cancelled task", self.cli("resume", parent, code=2).stderr)
        self.assertIn(f"waiting for prerequisite {parent} (cancelled)", self.cli("run", child, code=2).stderr)
        self.assertIn("Unknown task", self.cli("run", "absent", code=2).stderr)

    @contextmanager
    def running_model_job(self):
        requested = threading.Event()
        release = threading.Event()

        def handler(path, payload):
            if path == "/api/tags":
                return 200, {"models": [{"name": MODEL, "size": 1}]}
            requested.set()
            release.wait(10)
            return 200, {"done": True, "message": {"content": '{"summary":"Fixture result"}'}}

        with local_model(handler) as (port, _):
            self.env["ENGINEER_OLLAMA_PORT"] = str(port)
            job = self.queue("Inspect demo.py", "--model", MODEL, "--mode", "inspect")
            proc = subprocess.Popen([sys.executable, "-B", "-m", "engineer", "run", job],
                                    cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            try:
                self.assertTrue(requested.wait(8), "worker did not reach the model")
                yield job, proc, release
            finally:
                release.set()
                if proc.poll() is None:
                    proc.kill()
                proc.communicate(timeout=10)

    def test_active_worker_cannot_be_overridden(self):
        with self.running_model_job() as (job, proc, release):
            self.assertIn("Another worker process is active",
                          self.cli("recover", job, "--worker-stopped", code=2).stderr)
            self.assertIn("Another worker process is active", self.cli("run", job, code=2).stderr)
            self.assertIn("Cannot pause a running task", self.cli("pause", job, code=2).stderr)
            release.set()
            proc.communicate(timeout=8)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(self.cli("status", job)[0]["status"], "completed")

    @unittest.skipUnless(os.name == "posix", "SIGTERM behavior is POSIX-specific")
    def test_sigterm_records_interruption_and_allows_recovery(self):
        with self.running_model_job() as (job, proc, _):
            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=8)
            self.assertEqual(proc.returncode, 143)
            item, = self.cli("review", job)
            self.assertEqual(item["status"], "blocked")
            self.assertIn("SIGTERM", item["result"]["error"])
        self.assertEqual(self.cli("recover", job)["status"], "queued")

    @unittest.skipUnless(os.name == "posix", "Hard-stop behavior is exercised on POSIX")
    def test_hard_stop_releases_lock_and_requires_explicit_recovery(self):
        with self.running_model_job() as (job, proc, _):
            proc.kill()
            proc.communicate(timeout=8)
            self.assertEqual(self.cli("status", job)[0]["status"], "running")
            self.assertIn("still marked running", self.cli("recover", job, code=2).stderr)
            self.assertEqual(self.cli("recover", job, "--worker-stopped")["status"], "queued")
        self.assertEqual(self.cli("status", job)[0]["status"], "queued")


if __name__ == "__main__":
    unittest.main()
