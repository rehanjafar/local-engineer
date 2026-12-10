"""A dependency-free, keyboard-first terminal for the Local Engineer queue."""

import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata

from . import models, repo, worker
from .store import Store

LABELS = {
    "queued": "Queued", "paused": "Paused", "running": "Running",
    "review": "Patch ready for review", "verified": "Checks passed",
    "completed": "Completed", "blocked": "Blocked", "failed": "Failed",
    "cancelled": "Cancelled",
}
MENU = (
    "n New task  r Run  v Review  d Diff  p Pause/resume  c Cancel  k Recover\n"
    "j Pick project  a Add project  f Filter queue  m Models  q Quit"
)
PREVIEW_LIMIT = 160
PATCH_LIMIT = 2_000_000


def printable(value):
    """Keep model/repository output from writing terminal control characters."""
    return "".join(char if char in "\n\t" or unicodedata.category(char) != "Cc" else "?"
                   for char in str(value))


class Workbench:
    def __init__(self, store, source, target, active=None):
        self.store = store
        self.source = source
        self.target = target
        self.active = active
        self.filter_project = False
        self.color = target.isatty() and os.environ.get("TERM") not in (None, "dumb") and "NO_COLOR" not in os.environ

    def write(self, value=""):
        print(printable(value), file=self.target, flush=True)

    def title(self, value):
        if self.color:
            print(f"\x1b[1;36m{value}\x1b[0m", file=self.target, flush=True)
        else:
            self.write(value)

    def read(self, prompt):
        print(prompt, end="", file=self.target, flush=True)
        line = self.source.readline()
        if not line:
            raise EOFError
        return line.strip()

    def attach(self, directory):
        resolved = Path(directory).expanduser().resolve(strict=True)
        root = Path(os.fsdecode(repo.git(resolved, "rev-parse", "--show-toplevel").rstrip(b"\r\n"))).resolve()
        repo.revision(root)
        self.active = self.store.attach(root)
        self.write(f"Using {self.active}: {root}")

    def project(self):
        choices = self.store.dashboard()["projects"]
        if not choices:
            raise ValueError("No project attached yet. Choose a to attach a Git checkout.")
        default = self.active if self.active in choices else choices[0] if len(choices) == 1 else None
        for number, name in enumerate(choices, 1):
            self.write(f"  {number:>2}. {name}")
        prompt = f"Project [{printable(default)}]: " if default else "Project number: "
        answer = self.read(prompt)
        if not answer and default:
            return default
        if not answer.isascii() or not answer.isdecimal() or len(answer) > 5 or not 1 <= int(answer) <= len(choices):
            raise ValueError("Choose one of the project numbers.")
        self.active = choices[int(answer) - 1]
        return self.active

    def show_models(self):
        names = sorted(models.installed())
        if not names:
            self.write("Ollama is running, but there are no local models installed.")
        else:
            self.write("Installed Ollama models:")
            for index, name in enumerate(names, 1):
                self.write(f"  {index:>2}. {name}")
        return names

    def new_task(self):
        project_name = self.project()
        objective = self.read("What should the task do? ")
        if not objective or len(objective) > 3000:
            raise ValueError("Use a short, concrete objective (1–3000 characters).")
        mode = self.read("Mode: edit / inspect / check [edit]: ") or "edit"
        if mode not in {"edit", "inspect", "check"}:
            raise ValueError("Mode must be edit, inspect, or check.")
        selected = None
        if mode != "check":
            try:
                choices = self.show_models()
            except (ValueError, OSError) as error:
                self.write(error)
                choices = []
            if choices:
                answer = self.read("Model number [automatic]: ")
                if answer:
                    if not answer.isascii() or not answer.isdecimal() or len(answer) > 5 or not 1 <= int(answer) <= len(choices):
                        raise ValueError("Choose one of the model numbers.")
                    selected = choices[int(answer) - 1]
                else:
                    available = dict.fromkeys(choices)
                    try:
                        selected = models.select(available)
                    except ValueError:
                        selected = choices[0]
                    self.write(f"Using {selected}.")
            else:
                if self.read("Queue for later without a reachable model? [y/N]: ").lower() not in {"y", "yes"}:
                    return
        project = self.store.project(project_name)
        base = repo.revision(project["path"])
        task_id = self.store.enqueue(project_name, base, objective, mode, selected, 0, None)
        row, = self.store.tasks(task_id)
        self.write(f"{LABELS.get(row['status'], row['status'])}: {task_id} at {base[:8]}")
        self.write("Choose r to run it or v to read its report.")

    def checked_patch(self, data):
        name = data["patch"]
        directory = (self.store.home / "patches").resolve()
        if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("The stored patch has an invalid filename.")
        patch = directory / name
        if patch.is_symlink() or not patch.is_file():
            raise ValueError("The stored patch is missing or is not a regular file.")
        with patch.open("rb") as stream:
            contents = stream.read(PATCH_LIMIT + 1)
        if len(contents) > PATCH_LIMIT:
            raise ValueError("The stored patch exceeds the workbench preview size limit.")
        if hashlib.sha256(contents).hexdigest() != data.get("sha256"):
            raise ValueError("The stored patch checksum has changed.")
        return patch, contents

    def review(self, task_id, *, diff=False):
        rows = self.store.tasks(task_id)
        if not rows:
            raise ValueError(f"Unknown task: {task_id}")
        row = rows[0]
        data = json.loads(row["result"]) if row["result"] else {}
        self.write(f"{LABELS.get(row['status'], row['status'])} · {row['project']} · {row['base'][:8]}")
        self.write(row["objective"])
        for label, key in (("Model", "model"), ("Summary", "summary"), ("Reason", "error")):
            if data.get(key):
                self.write(f"{label}: {data[key]}")
        checks = data.get("verification")
        if checks:
            self.write(f"Verification: {checks['status']}")
            if checks.get("reason") and checks["reason"] != data.get("error"):
                self.write(checks["reason"])
        if data.get("patch"):
            patch, contents = self.checked_patch(data)
            self.write("Patch (not applied):")
            self.write(f"  {patch}")
            if diff:
                # Verify and display the same bytes. Terminal output is never executed.
                lines = contents.decode("utf-8", errors="replace").split("\n")
                for line in lines[:PREVIEW_LIMIT]:
                    self.write(line.rstrip("\r"))
                if len(lines) > PREVIEW_LIMIT:
                    self.write(f"Preview limited to {PREVIEW_LIMIT} lines. Open the patch file for the rest.")
            else:
                self.write("  Choose d to preview the diff here.")
            self.write(f"  For the full report: engineer review {task_id} --markdown")
        elif diff:
            self.write("This task has no patch to preview.")

    def task_id(self, rows):
        answer = self.read("Task number or ID (Enter to go back): ")
        if not answer:
            return None
        if any(row["id"] == answer for row in rows):
            return answer
        if answer.isascii() and answer.isdecimal() and len(answer) <= 3:
            index = int(answer)
            if 1 <= index <= len(rows):
                return rows[index - 1]["id"]
        if len(answer) == 12 and all(char in "0123456789abcdef" for char in answer):
            return answer
        raise ValueError("Choose a displayed task number or its complete ID.")

    def loop(self):
        self.title("Local Engineer / Workbench")
        self.write("Tasks are pinned to Git commits. This screen never applies patches.")
        while True:
            scope = self.active if self.filter_project else None
            rows = self.store.dashboard(project=scope)["tasks"]
            self.write()
            self.title("Recent tasks")
            self.write(f"Project: {self.active or 'none'}  |  Queue: {scope or 'all projects'}")
            for index, row in enumerate(rows, 1):
                objective = " ".join(row["objective"].split())
                self.write(f" {index:>2}. {LABELS.get(row['status'], row['status'])} · {row['project']} · {objective} [{row['id']}]")
            if not rows:
                self.write("  Nothing queued yet.")
            self.write(MENU)
            try:
                action = self.read("workbench> ").lower()
                if action == "q":
                    return 0
                if not action:
                    continue
                if action == "a":
                    directory = self.read("Git checkout path [.]: ") or str(Path.cwd())
                    self.attach(directory)
                    continue
                if action == "j":
                    self.active = self.project()
                    continue
                if action == "f":
                    if not self.filter_project and not self.active:
                        self.active = self.project()
                    self.filter_project = not self.filter_project
                    continue
                if action == "m":
                    self.show_models()
                    continue
                if action == "n":
                    self.new_task()
                    continue
                if action not in {"r", "v", "d", "p", "c", "k"}:
                    raise ValueError("Choose one of the commands above.")
                task_id = self.task_id(rows)
                if task_id is None:
                    continue
                if action == "r":
                    self.write(f"Running {task_id}. Ctrl+C stops the current worker on this terminal.")
                    result = worker.run(self.store, task_id)
                    if result is None:
                        raise ValueError(self.store.task_unavailable(task_id))
                elif action == "p":
                    current = self.store.tasks(task_id)
                    operation = "resume" if current and current[0]["status"] == "paused" else "pause"
                    self.store.change_queued(task_id, operation)
                elif action == "c":
                    if self.read(f"Cancel task {task_id}? [y/N]: ").lower() not in {"y", "yes"}:
                        continue
                    self.store.change_queued(task_id, "cancel")
                elif action == "k":
                    current = self.store.tasks(task_id)
                    if current and current[0]["status"] == "review":
                        choice = self.read("Retry this task and replace its current review report? [y/N]: ")
                        if choice.lower() not in {"y", "yes"}:
                            continue
                    self.store.recover(task_id)
                self.review(task_id, diff=action == "d")
            except EOFError:
                return 0
            except ValueError as error:
                self.write(f"Cannot continue: {error}")
            except OSError as error:
                self.write(f"Cannot continue: {error}")
            except KeyboardInterrupt:
                self.write("\nInterrupted. Reopen the workbench to review or recover the task.")
                return 130


def main(directory=None):
    ui = Workbench(Store(), sys.stdin, sys.stdout)
    if directory is not None:
        ui.attach(directory)
    return ui.loop()
