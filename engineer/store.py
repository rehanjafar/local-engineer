from __future__ import annotations

import errno
import json
import os
import sqlite3
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4


def home() -> Path:
    default = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    return Path(os.environ.get("ENGINEER_HOME", default / "local-engineer")).expanduser().resolve()


class WorkerBusy(ValueError):
    """Another task currently owns this host's worker."""


class Store:
    def __init__(self, directory: Path | None = None) -> None:
        self.home = directory or home()
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.home / "state.sqlite3"
        with self.db() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    name TEXT PRIMARY KEY, path TEXT NOT NULL, checks TEXT NOT NULL, image TEXT
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name),
                    base TEXT NOT NULL, objective TEXT NOT NULL, mode TEXT NOT NULL,
                    model TEXT, priority INTEGER NOT NULL, depends TEXT REFERENCES tasks(id),
                    status TEXT NOT NULL, token TEXT, result TEXT, updated REAL NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    project TEXT NOT NULL REFERENCES projects(name), label TEXT NOT NULL,
                    body TEXT NOT NULL, PRIMARY KEY(project,label)
                );
                CREATE TABLE IF NOT EXISTS repository_observations (
                    project TEXT NOT NULL REFERENCES projects(name),
                    objective TEXT NOT NULL, base TEXT NOT NULL,
                    PRIMARY KEY(project, objective)
                );
                CREATE TABLE IF NOT EXISTS recipes (
                    name TEXT PRIMARY KEY, task TEXT NOT NULL REFERENCES tasks(id),
                    instructions TEXT NOT NULL, provenance TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    task TEXT NOT NULL, stamp REAL NOT NULL, status TEXT NOT NULL
                );
                """
            )

            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
            if "focus" not in columns:
                db.execute("ALTER TABLE tasks ADD COLUMN focus TEXT NOT NULL DEFAULT '[]'")

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def worker_lock(self) -> Iterator[None]:
        """Hold a process-owned lock; the OS releases it even after a hard stop."""
        filename = self.home / "worker.lock"
        descriptor = os.open(filename, os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(descriptor, "r+b") as handle:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise WorkerBusy("Another worker process is active for this state directory.") from exc
                raise
            yield

    def task_unavailable(self, task_id: str) -> str:
        with self.db() as db:
            row = db.execute(
                "SELECT t.status,t.depends,d.status AS dependency_status FROM tasks t "
                "LEFT JOIN tasks d ON d.id=t.depends WHERE t.id=?",
                (task_id,),
            ).fetchone()
        if row is None:
            return f"Unknown task: {task_id}"
        if row["status"] != "queued":
            hint = (
                " Use resume first."
                if row["status"] == "paused"
                else " Use recover to retry."
                if row["status"] in {"review", "blocked", "failed"}
                else ""
            )
            return f"Task {task_id} is {row['status']}, not queued.{hint}"
        if row["depends"] and row["dependency_status"] not in {"verified", "completed"}:
            return f"Task {task_id} is waiting for prerequisite {row['depends']} ({row['dependency_status']})."
        return f"Task {task_id} is queued. Try run again."

    def change_queued(self, task_id: str, action: str) -> str:
        sources, target = {
            "pause": (("queued",), "paused"),
            "resume": (("paused",), "queued"),
            "cancel": (("queued", "paused"), "cancelled"),
        }[action]
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown task: {task_id}")
            if row["status"] == target:
                return target
            if row["status"] not in sources:
                raise ValueError(
                    f"Cannot {action} a {row['status']} task. Only {', '.join(sources)} tasks can be {target}."
                )
            db.execute("UPDATE tasks SET status=?,updated=? WHERE id=?", (target, time.time(), task_id))
            self.event(db, task_id, target)
        return target

    def project(self, name: str) -> dict[str, Any]:
        with self.db() as db:
            row = db.execute("SELECT * FROM projects WHERE name=?", (name,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown project: {name}")
        return dict(row)

    def register(
        self,
        name: str,
        path: str | Path,
        checks: Sequence[Sequence[str]],
        image: str | None,
    ) -> None:
        with self.db() as db:
            db.execute(
                "INSERT INTO projects VALUES(?,?,?,?) ON CONFLICT(name) DO UPDATE SET "
                "path=excluded.path, checks=excluded.checks, image=excluded.image",
                (name, str(path), json.dumps([list(c) for c in checks]), image),
            )

    def attach(self, path: Path) -> str:
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT name FROM projects WHERE path=? ORDER BY name LIMIT 1", (str(path),)
            ).fetchone()
            if existing:
                return str(existing["name"])
            name = path.name
            suffix = 2
            while db.execute("SELECT 1 FROM projects WHERE name=?", (name,)).fetchone():
                name = f"{path.name} ({suffix})"
                suffix += 1
            db.execute("INSERT INTO projects VALUES(?,?,'[]',NULL)", (name, str(path)))
            return name

    def enqueue(
        self,
        name: str,
        base: str,
        objective: str,
        mode: str,
        model: str | None,
        priority: int,
        depends: str | None,
        focus: Sequence[str] = (),
    ) -> str:
        task_id = uuid4().hex[:12]
        now = time.time()
        focus_json = json.dumps(list(focus))
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id FROM tasks WHERE project=? AND base=? AND objective=? AND mode=? "
                "AND model IS ? AND depends IS ? AND focus=? AND status IN ('queued','paused','running')",
                (name, base, objective, mode, model, depends, focus_json),
            ).fetchone()
            if existing:
                return str(existing["id"])
            db.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,NULL,NULL,?,?,?)",
                (
                    task_id,
                    name,
                    base,
                    objective,
                    mode,
                    model,
                    priority,
                    depends,
                    "queued",
                    now,
                    now,
                    focus_json,
                ),
            )
            self.event(db, task_id, "queued")
        return task_id

    @staticmethod
    def event(db: sqlite3.Connection, task_id: str, status: str) -> None:
        db.execute("INSERT INTO events VALUES(?,?,?)", (task_id, time.time(), status))

    def claim(self, task_id: str | None = None) -> dict[str, Any] | None:
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT id FROM tasks WHERE status='running'").fetchone()
            if previous:
                raise WorkerBusy(
                    f"Task {previous['id']} is still marked running. After confirming its worker "
                    f"stopped, run recover {previous['id']} --worker-stopped."
                )
            row = db.execute(
                "SELECT t.* FROM tasks t LEFT JOIN tasks d ON t.depends=d.id "
                "WHERE t.status='queued' AND (t.depends IS NULL OR d.status IN ('verified','completed')) "
                "AND (? IS NULL OR t.id=?) ORDER BY t.priority DESC,t.created LIMIT 1",
                (task_id, task_id),
            ).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute(
                "UPDATE tasks SET status='running',token=?,updated=? WHERE id=?",
                (token, time.time(), row["id"]),
            )
            self.event(db, row["id"], "running")
            return {**dict(row), "token": token}

    def record_progress(self, task: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        with self.db() as db:
            row = db.execute(
                "UPDATE tasks SET result=?,updated=? WHERE id=? AND status='running' AND token=?",
                (json.dumps(result), time.time(), task["id"], task["token"]),
            )
            if not row.rowcount:
                raise ValueError("Manager no longer owns this task")

    def finish(self, task: Mapping[str, Any], status: str, result: Mapping[str, Any]) -> None:
        with self.db() as db:
            row = db.execute(
                "UPDATE tasks SET status=?,token=NULL,result=?,updated=? "
                "WHERE id=? AND status='running' AND token=?",
                (status, json.dumps(result), time.time(), task["id"], task["token"]),
            )
            if row.rowcount:
                self.event(db, task["id"], status)

    def tasks(self, task_id: str | None = None) -> list[dict[str, Any]]:
        with self.db() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,project,base,objective,mode,model,priority,focus,status,result,depends,updated,created "
                    "FROM tasks WHERE (? IS NULL OR id=?) ORDER BY created DESC",
                    (task_id, task_id),
                )
            ]

    def dashboard(self, project: str | None = None) -> dict[str, Any]:
        with self.db() as db:
            projects = [
                str(row["name"])
                for row in db.execute("SELECT name FROM projects WHERE path <> '' ORDER BY name")
            ]
            tasks = [
                dict(row)
                for row in db.execute(
                    "SELECT id,project,substr(objective,1,120) AS objective,status FROM tasks "
                    "WHERE (? IS NULL OR project=?) ORDER BY created DESC LIMIT 20",
                    (project, project),
                )
            ]
        return {"projects": projects, "tasks": tasks}

    def recover(self, task_id: str, force: bool = False) -> None:
        with self.worker_lock(), self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None or row["status"] not in {"running", "blocked", "failed", "review"}:
                raise ValueError("Task cannot be requeued from its current state")
            if row["status"] == "running" and not force:
                raise ValueError(
                    "Task is still marked running. Confirm its worker stopped before using --worker-stopped."
                )
            db.execute(
                "UPDATE tasks SET status='queued',token=NULL,result=NULL,updated=? WHERE id=?",
                (time.time(), task_id),
            )
            self.event(db, task_id, "queued")

    def note(self, project: str, label: str, body: str) -> None:
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO notes VALUES(?,?,?)", (project, label, body))

    def notes(self, project: str) -> dict[str, str]:
        with self.db() as db:
            return {
                str(row["label"]): str(row["body"])
                for row in db.execute(
                    "SELECT label,body FROM notes WHERE project=? ORDER BY label LIMIT 30", (project,)
                )
            }

    def save_recipe(
        self,
        name: str,
        task_id: str,
        instructions: str,
        provenance: Mapping[str, Any],
    ) -> None:
        with self.db() as db:
            changed = db.execute(
                "INSERT INTO recipes SELECT ?,id,?,?,? FROM tasks WHERE id=? AND status='verified' "
                "ON CONFLICT(name) DO NOTHING",
                (name, instructions, json.dumps(provenance), time.time(), task_id),
            ).rowcount
        if not changed:
            raise ValueError("Recipe already exists or its source task is not verified")

    def recipes(self, name: str | None = None) -> list[dict[str, Any]]:
        with self.db() as db:
            return [
                {**dict(row), "provenance": json.loads(row["provenance"])}
                for row in db.execute(
                    "SELECT * FROM recipes WHERE (? IS NULL OR name=?) ORDER BY name", (name, name)
                )
            ]

    def observe(self, project: str, base: str, objective: str) -> dict[str, Any]:
        """Remember the last revision and atomically queue a read-only review."""
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT base FROM repository_observations WHERE project=? AND objective=?",
                (project, objective),
            ).fetchone()
            if previous and previous["base"] == base:
                return {"status": "unchanged", "base": base}
            db.execute(
                "INSERT OR REPLACE INTO repository_observations VALUES(?,?,?)",
                (project, objective, base),
            )
            if not previous:
                return {"status": "observing", "base": base}
            task_id = uuid4().hex[:12]
            now = time.time()
            db.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?,NULL,0,NULL,'queued',NULL,NULL,?,?,'[]')",
                (task_id, project, base, objective, "inspect", now, now),
            )
            self.event(db, task_id, "queued")
            return {"status": "queued", "id": task_id, "base": base, "previous": previous["base"]}
