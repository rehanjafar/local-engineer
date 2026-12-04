"""Exercise the menu using its public entry point and isolated Git/Ollama fixtures."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import test_cli
from engineer.workbench import printable

ROOT = Path(__file__).resolve().parents[1]


class TerminalWorkbench(unittest.TestCase):
    def setUp(self):
        # Reuse the disposable CLI fixture without collecting its test methods twice.
        self.fixture = test_cli.Cli()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.fixture_repository()

    def terminal(self, text):
        return subprocess.run(
            [sys.executable, "-B", "-m", "engineer", "workbench", str(self.fixture.project)],
            input=text, text=True, capture_output=True, encoding="utf-8",
            cwd=ROOT, env={**self.fixture.env, "PYTHONIOENCODING": "utf-8"}, timeout=20,
        )

    def test_menu_queues_pauses_and_reviews_a_real_git_patch(self):
        def response(path, payload):
            if path == "/api/tags":
                return 200, {"models": [{"name": test_cli.MODEL, "size": 42}]}
            return 200, {"done": True, "message": {"content": json.dumps({
                "summary": "Use addition", "changes": [
                    {"path": "maths.py", "old": "return a - b", "new": "return a + b"},
                ],
            })}}

        with test_cli.local_model(response) as (port, _):
            self.fixture.env["ENGINEER_OLLAMA_PORT"] = str(port)
            output = self.terminal("n\n\nFix total\n\n\np\n1\np\n1\nr\n1\nv\n1\nq\n")
        self.assertEqual(output.returncode, 0, output.stderr)
        for line in ("Installed Ollama models", "Paused", "Use addition", "Patch (not applied)"):
            self.assertIn(line, output.stdout)
        self.assertEqual(self.fixture.git("status", "--porcelain"), "")
        data = json.loads(self.fixture.cli("status").stdout)
        item, = data
        self.assertEqual(item["status"], "review")
        self.assertIn("+    return a + b", (self.fixture.state / "patches" / item["result"]["patch"]).read_text())

    def test_disconnected_model_can_be_declined_and_menu_exits_on_eof(self):
        with test_cli.local_model(lambda path, payload: (200, {"models": []})) as (port, _):
            self.fixture.env["ENGINEER_OLLAMA_PORT"] = str(port)
            output = self.terminal("n\n\nFix total\n\nn\n")
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertIn("no local models installed", output.stdout)
        self.assertEqual(json.loads(self.fixture.cli("status").stdout), [])
        self.assertNotIn("\x1b", output.stdout)

    def test_control_characters_do_not_escape_to_the_terminal(self):
        self.assertEqual(printable("\x1b]0;test\x07"), "?]0;test?")


if __name__ == "__main__":
    unittest.main()
