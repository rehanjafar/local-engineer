from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest

from engineer import repo, worker, workflows
from engineer.store import Store


class MacWorkflows(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)

    def commit(self):
        repo.git(self.root, "add", ".")
        repo.git(self.root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "commit", "-qm", "Fixture")

    def test_detects_next_pnpm_and_runs_committed_python_suite(self):
        package = {"dependencies": {"next": "1.0.0"}, "scripts": {"test": "vitest", "build": "next build"}}
        (self.root / "package.json").write_text(json.dumps(package))
        (self.root / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n")
        (self.root / "test_project.py").write_text(
            "import subprocess\nimport unittest\n"
            "class TestProject(unittest.TestCase):\n"
            "    def test_git_history(self):\n"
            "        self.assertTrue(subprocess.check_output(['git', 'rev-parse', 'HEAD']).strip())\n"
        )
        self.commit()
        (self.root / "test_project.py").write_text("raise RuntimeError('uncommitted')\n")
        profile = workflows.inspect(self.root)
        self.assertEqual(profile["stacks"], ["Next.js", "Python"])
        self.assertEqual(profile["commands"]["build"], ["pnpm", "run", "build"])
        result = workflows.baseline(self.root, "python-test")
        self.assertEqual(result["exit"], 0, result["output"])
        self.assertIn("Ran 1 test", result["output"])
        self.assertIn("uncommitted", (self.root / "test_project.py").read_text())

    def test_focus_reaches_model_and_changes_deduplication(self):
        (self.root / "alpha.py").write_text("x = 'alpha'\n")
        (self.root / "zebra.py").write_text("x = 'zebra'\n")
        self.commit()
        state = Store(self.root.parent / "state")
        state.register("demo", self.root, [], None)
        base = repo.revision(self.root)
        first = state.enqueue("demo", base, "Inspect this", "inspect", None, 0, None, ["zebra.py"])
        second = state.enqueue("demo", base, "Inspect this", "inspect", None, 0, None, ["alpha.py"])
        self.assertNotEqual(first, second)

        def generate(model, system, payload):
            self.assertEqual(next(iter(payload["repository"]["sources"])), "zebra.py")
            return {"summary": "Reviewed zebra.py", "changes": []}

        result = worker.run(state, first, loader=lambda: {"qwen3.5:9b": {}}, generator=generate)
        self.assertEqual(result["status"], "completed")
        row = state.tasks(first)[0]
        row["result"] = json.loads(row["result"])
        self.assertIn("Reviewed zebra.py", workflows.markdown(row))
        self.assertIsNone(row["result"].get("patch"))

    def test_migrates_existing_queue(self):
        directory = self.root.parent / "state"
        store = Store(directory)
        store.register("demo", self.root, [], None)
        task = store.enqueue("demo", "a" * 40, "Existing", "inspect", None, 0, None)
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("ALTER TABLE tasks DROP COLUMN focus")
        reopened = Store(directory)
        self.assertEqual(reopened.claim(task)["focus"], "[]")

    def test_repository_observer_queues_one_read_only_task_per_new_revision(self):
        state = Store(self.root.parent / "state")
        state.register("demo", self.root, [], None)
        old, new = "a" * 40, "b" * 40
        objective = "Review committed parser changes"
        self.assertEqual(state.observe("demo", old, objective)["status"], "observing")
        event = state.observe("demo", new, objective)
        self.assertEqual(event["status"], "queued")
        self.assertEqual(state.observe("demo", new, objective)["status"], "unchanged")
        task = state.claim(event["id"])
        self.assertEqual((task["mode"], task["base"]), ("inspect", new))

    def test_semantic_retrieval_preserves_explicit_focus(self):
        (self.root / "alpha.mjs").write_text("export const alpha = 21;\n")
        (self.root / "zebra.cjs").write_text("module.exports = {zebra: 46};\n")
        self.commit()
        base = repo.revision(self.root)
        names = repo.snapshot(self.root, base)
        self.assertIn("alpha.mjs", names)
        result = repo.context(self.root, base, names, "Find zebra", ["alpha.mjs"],
                              ranker=lambda _, snippets: list(reversed(snippets)))
        self.assertEqual(result["retrieval"], "lexical+semantic")
        self.assertEqual(next(iter(result["sources"])), "alpha.mjs")

    def test_long_file_excerpts_and_exact_passage_edits(self):
        text = "export const prefix = 1;\n" + "// filler\n" * 500
        text += "export function registerWidgetRoutes() { return 21; }\n"
        path = self.root / "routes.mjs"
        path.write_text(text)
        self.commit()
        base = repo.revision(self.root)
        names = repo.snapshot(self.root, base)
        context = repo.context(self.root, base, names, "Fix registerWidgetRoutes", ["routes.mjs"])
        sources = context["sources"]
        self.assertTrue(sources["routes.mjs"]["truncated"])
        self.assertIn("registerWidgetRoutes", sources["routes.mjs"]["text"])
        with self.assertRaisesRegex(ValueError, "old/new"):
            repo.changes(self.root, base, names, {"changes": [{"path": "routes.mjs", "content": "lost"}]}, sources)
        change = {"path": "routes.mjs", "old": "return 21;", "new": "return 67;"}
        result = repo.changes(self.root, base, names, {"changes": [change]}, sources)
        self.assertEqual(result["routes.mjs"], text.replace("21", "67"))
        with self.assertRaisesRegex(ValueError, "one exact"):
            repo.changes(self.root, base, names, {"changes": [{**change, "old": "// filler"}]}, sources)
