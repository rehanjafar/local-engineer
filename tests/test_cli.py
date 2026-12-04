"""Exercise the public CLI against real Git/SQLite and a local Ollama HTTP fixture."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


TOOLKIT = Path(__file__).resolve().parents[1]
MODEL = "fixture:latest"
WRONG = "def total(a, b):\n    return a - b\n"
FIXED = "def total(a, b):\n    return a + b\n"


@contextmanager
def local_model(respond):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length)) if length else None
            calls.append((self.path, payload))
            code, body = respond(self.path, payload)
            content = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Some worker lifecycle tests intentionally disconnect mid-request.

        do_GET = do_POST = handle_request

        def log_message(self, fmt, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server.server_port, calls
        finally:
            server.shutdown()
            thread.join()


class Cli(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="engineer-cli-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / "demo"
        self.state = self.root / "state"
        self.env = {
            **os.environ,
            "ENGINEER_HOME": str(self.state),
            "ENGINEER_SEMANTIC": "0",
        }

    def cli(self, *args, code=0):
        run = subprocess.run(
            [sys.executable, "-B", "-m", "engineer", *map(str, args)],
            env=self.env, cwd=TOOLKIT,
            encoding="utf-8", capture_output=True, timeout=20,
        )
        self.assertEqual(run.returncode, code, (run.stdout, run.stderr))
        return run

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.project), *map(str, args)], check=True,
                              capture_output=True, encoding="utf-8", timeout=10).stdout.strip()

    def fixture_repository(self):
        self.project.mkdir()
        self.git("init", "-q")
        self.git("config", "core.autocrlf", "false")
        (self.project / "maths.py").write_bytes(WRONG.encode())
        self.git("add", "maths.py")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "commit", "-qm", "Initial project")
        return self.git("rev-parse", "HEAD")

    def test_patch_and_checkpoint_from_the_cli(self):
        base = self.fixture_repository()

        def respond(path, payload):
            if path == "/api/tags":
                return 200, {"models": [
                    {"name": MODEL, "size": 42, "digest": "test-only"},
                    {"name": "provider-model", "size": 42, "remote_host": "remote"},
                ]}
            if path == "/api/chat":
                user = json.loads(payload["messages"][1]["content"])
                answer = ({"total": 67} if user["objective"] == "Compute 21 + 46."
                          else {"summary": "Use addition", "changes": [{
                              "path": "maths.py", "old": "return a - b", "new": "return a + b"
                          }]})
                return 200, {"done": True, "done_reason": "stop",
                             "message": {"content": json.dumps(answer)}}
            return 404, {"error": "Unexpected fixture request"}

        with local_model(respond) as (port, calls):
            self.env["ENGINEER_OLLAMA_PORT"] = str(port)
            doctor = json.loads(self.cli("doctor").stdout)
            self.assertEqual(doctor["local_models"], [MODEL])
            self.assertEqual(json.loads(self.cli("model-smoke", MODEL).stdout)[0]["status"], "passed")
            self.cli("register", "demo", self.project)
            task = json.loads(self.cli("queue", "demo", "Fix maths total", "--model", MODEL,
                                       "--focus", "maths.py").stdout)["id"]
            # The real index and worktree must stay untouched, even if the user has unsaved work.
            dirty = self.project / "maths.py"
            dirty.write_text("# local edits not visible to the model\n", encoding="utf-8")
            result = json.loads(self.cli("run", "--drain").stdout)
            self.assertEqual((result["id"], result["status"]), (task, "review"))
            self.assertEqual(result["verification"]["status"], "unconfigured")
            self.assertEqual(dirty.read_text(encoding="utf-8"), "# local edits not visible to the model\n")
            work_request = json.loads(calls[-1][1]["messages"][1]["content"])
            self.assertEqual(work_request["repository"]["sources"]["maths.py"]["text"], WRONG)

        row = json.loads(self.cli("review", task).stdout)[0]
        self.assertEqual(row["base"], base)
        self.assertIn("Use addition", self.cli("review", task, "--markdown").stdout)
        patch = Path(row["patch_path"])
        self.assertTrue(patch.is_file())
        # Applying the patch is a separate, explicit reviewer action in this disposable fixture.
        self.git("checkout", "--", "maths.py")
        self.git("apply", "--check", patch)
        self.git("apply", patch)
        self.assertEqual(dirty.read_text(encoding="utf-8"), FIXED)

        checkpoint = self.root / "handoff.zip"
        new_state = self.root / "restored"
        self.cli("checkpoint", checkpoint)
        self.cli("restore", checkpoint, new_state)
        self.env["ENGINEER_HOME"] = str(new_state)
        restored_row = json.loads(self.cli("review", task).stdout)[0]
        self.assertEqual(Path(restored_row["patch_path"]).read_bytes(), patch.read_bytes())
        self.assertEqual(json.loads(self.cli("dashboard").stdout)["projects"], [])

    def test_check_without_a_verifier_explains_the_blocker(self):
        self.fixture_repository()
        self.cli("register", "demo", self.project)
        row = json.loads(self.cli("queue", "demo", "Run configured checks", "--mode", "check").stdout)
        result = json.loads(self.cli("run", row["id"], code=1).stdout)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("No checks registered", result["error"])
        self.assertIn("No checks registered", self.cli("review", row["id"], "--markdown").stdout)

    def test_bad_model_responses_are_actionable(self):
        with local_model(lambda path, payload: (200, b'["not", "ollama"]')) as (port, _):
            self.env["ENGINEER_OLLAMA_PORT"] = str(port)
            run = self.cli("model-smoke", MODEL, code=2)
            self.assertIn("unexpected response", run.stderr)
            self.assertNotIn("Traceback", run.stderr)
        self.env["ENGINEER_OLLAMA_PORT"] = "https://remote.example"
        run = self.cli("model-smoke", MODEL, code=2)
        self.assertIn("ENGINEER_OLLAMA_PORT must be an integer", run.stderr)


if __name__ == "__main__":
    unittest.main()
