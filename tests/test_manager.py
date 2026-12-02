import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from engineer import manager, repo, worker, workflows
from engineer.store import Store


class ManagerTests(unittest.TestCase):
    def test_manager_selects_specialists_and_keeps_individual_failures(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            root = folder / "project"
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "main.py").write_text("def start():\n    return 42\n")
            repo.git(root, "add", ".")
            repo.git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                     "commit", "-qm", "Fixture")
            store = Store(folder / "state")
            store.register("demo", root, [], None)
            task_id = store.enqueue("demo", repo.revision(root), "Trace startup", "manage", None, 0, None)
            calls = []

            def generate(model, system, payload):
                calls.append(system)
                if system == manager.PLANNER:
                    return {"jobs": [{"role": "trace", "question": "Trace start", "focus": ["main.py"]},
                                     {"role": "tests", "question": "Find tests"}]}
                if system == manager.SPECIALIST:
                    if payload["question"] == "Find tests":
                        raise ValueError("Test review unavailable")
                    self.assertIn("main.py", payload["repository"]["sources"])
                    in_progress = store.tasks(task_id)[0]
                    self.assertEqual(in_progress["status"], "running")
                    self.assertIn("assignments", json.loads(in_progress["result"]))
                    return {"summary": "Startup is in main.py."}
                self.assertEqual(payload["unavailable_roles"], ["tests"])
                return {"summary": "main.py defines startup. Test coverage was not established."}

            result = worker.run(store, task_id, loader=lambda: {"qwen3.5:9b": {}}, generator=generate)
            self.assertEqual(calls, [manager.PLANNER, manager.SPECIALIST, manager.SPECIALIST, manager.SYNTHESIS])
            self.assertEqual(result["status"], "completed")
            self.assertTrue(result["partial"])
            self.assertNotIn("patch", result)
            row = store.tasks(task_id)[0]
            row["result"] = json.loads(row["result"])
            self.assertIn("tests (failed)", workflows.markdown(row))

    def test_plan_rejects_unknown_roles_and_paths(self):
        for job in ({"role": "shell", "question": "Run a command"},
                    {"role": "trace", "question": "Read", "focus": ["../other.py"]}):
            with self.assertRaises(ValueError):
                manager.plan_jobs({"jobs": [job]}, {"main.py": "100644"}, 5)
