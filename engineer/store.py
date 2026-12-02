from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4


def home():
    default = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    return Path(os.environ.get("ENGINEER_HOME", default / "local-engineer")).expanduser().resolve()


class WorkerBusy(ValueError):
    """Another task currently owns this host's worker."""


class Store:
    def __init__(self, directory=None):
        self.home = directory or home()
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.home / "state.sqlite3"
        with self.db() as db:
            db.executescript("""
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
            """)

            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
            if "focus" not in columns:
                db.execute("ALTER TABLE tasks ADD COLUMN focus TEXT NOT NULL DEFAULT '[]'")

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def project(self, name):
        with self.db() as db:
            row = db.execute("SELECT * FROM projects WHERE name=?", (name,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown project: {name}")
        return dict(row)

    def register(self, name, path, checks, image):
        with self.db() as db:
            db.execute("INSERT INTO projects VALUES(?,?,?,?) ON CONFLICT(name) DO UPDATE SET "
                       "path=excluded.path, checks=excluded.checks, image=excluded.image",
                       (name, str(path), json.dumps(checks), image))

    def attach(self, path):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT name FROM projects WHERE path=? ORDER BY name LIMIT 1", (str(path),)).fetchone()
            if existing:
                return existing["name"]
            name = path.name
            suffix = 2
            while db.execute("SELECT 1 FROM projects WHERE name=?", (name,)).fetchone():
                name = f"{path.name} ({suffix})"
                suffix += 1
            db.execute("INSERT INTO projects VALUES(?,?,'[]',NULL)", (name, str(path)))
            return name

    def enqueue(self, name, base, objective, mode, model, priority, depends, focus=()):
        task_id = uuid4().hex[:12]
        now = time.time()
        focus = json.dumps(list(focus))
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id FROM tasks WHERE project=? AND base=? AND objective=? AND mode=? "
                "AND model IS ? AND depends IS ? AND focus=? AND status IN ('queued','running')",
                (name, base, objective, mode, model, depends, focus),
            ).fetchone()
            if existing:
                return existing["id"]
            db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,NULL,NULL,?,?,?)",
                       (task_id, name, base, objective, mode, model, priority, depends, "queued", now, now, focus))
            self.event(db, task_id, "queued")
        return task_id

    @staticmethod
    def event(db, task_id, status):
        db.execute("INSERT INTO events VALUES(?,?,?)", (task_id, time.time(), status))

    def claim(self, task_id=None):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM tasks WHERE status='running'").fetchone():
                raise WorkerBusy("A task already owns the worker. Use recover only after its process has stopped.")
            row = db.execute(
                "SELECT t.* FROM tasks t LEFT JOIN tasks d ON t.depends=d.id "
                "WHERE t.status='queued' AND (t.depends IS NULL OR d.status IN ('verified','completed')) "
                "AND (? IS NULL OR t.id=?) ORDER BY t.priority DESC,t.created LIMIT 1",
                (task_id, task_id),
            ).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute("UPDATE tasks SET status='running',token=?,updated=? WHERE id=?",
                       (token, time.time(), row["id"]))
            self.event(db, row["id"], "running")
            return {**dict(row), "token": token}

    def record_progress(self, task, result):
        with self.db() as db:
            row = db.execute(
                "UPDATE tasks SET result=?,updated=? WHERE id=? AND status='running' AND token=?",
                (json.dumps(result), time.time(), task["id"], task["token"]),
            )
            if not row.rowcount:
                raise ValueError("Manager no longer owns this task")

    def finish(self, task, status, result):
        with self.db() as db:
            row = db.execute(
                "UPDATE tasks SET status=?,token=NULL,result=?,updated=? "
                "WHERE id=? AND status='running' AND token=?",
                (status, json.dumps(result), time.time(), task["id"], task["token"]),
            )
            if row.rowcount:
                self.event(db, task["id"], status)

    def tasks(self, task_id=None):
        with self.db() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,project,base,objective,status,result,depends,updated FROM tasks "
                "WHERE (? IS NULL OR id=?) ORDER BY created DESC", (task_id, task_id))]

    def dashboard(self):
        with self.db() as db:
            projects = [row["name"] for row in db.execute("SELECT name FROM projects WHERE path <> '' ORDER BY name")]
            tasks = [dict(row) for row in db.execute(
                "SELECT id,project,substr(objective,1,120) AS objective,status FROM tasks "
                "ORDER BY created DESC LIMIT 20")]
        return {"projects": projects, "tasks": tasks}

    def recover(self, task_id, force=False):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status,updated FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None or row["status"] not in {"running", "blocked", "failed", "review"}:
                raise ValueError("Task cannot be requeued from its current state")
            if row["status"] == "running" and time.time() - row["updated"] < 1800 and not force:
                raise ValueError("Recent running task. Confirm its worker stopped before using --worker-stopped.")
            db.execute("UPDATE tasks SET status='queued',token=NULL,result=NULL,updated=? WHERE id=?",
                       (time.time(), task_id))
            self.event(db, task_id, "queued")

    def note(self, project, label, body):
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO notes VALUES(?,?,?)", (project, label, body))

    def notes(self, project):
        with self.db() as db:
            return {row["label"]: row["body"] for row in db.execute(
                "SELECT label,body FROM notes WHERE project=? ORDER BY label LIMIT 30", (project,))}


    def save_recipe(self, name, task_id, instructions, provenance):
        with self.db() as db:
            changed = db.execute(
                "INSERT INTO recipes SELECT ?,id,?,?,? FROM tasks WHERE id=? AND status='verified' "
                "ON CONFLICT(name) DO NOTHING",
                (name, instructions, json.dumps(provenance), time.time(), task_id),
            ).rowcount
        if not changed:
            raise ValueError("Recipe already exists or its source task is not verified")

    def recipes(self, name=None):
        with self.db() as db:
            return [{**dict(row), "provenance": json.loads(row["provenance"])} for row in db.execute(
                "SELECT * FROM recipes WHERE (? IS NULL OR name=?) ORDER BY name", (name, name))]


    def observe(self, project, base, objective):
        """Remember the last revision and atomically queue a read-only review."""
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT base FROM repository_observations WHERE project=? AND objective=?",
                (project, objective),
            ).fetchone()
            if previous and previous["base"] == base:
                return {"status": "unchanged", "base": base}
            db.execute("INSERT OR REPLACE INTO repository_observations VALUES(?,?,?)",
                       (project, objective, base))
            if not previous:
                return {"status": "observing", "base": base}
            task_id = uuid4().hex[:12]
            now = time.time()
            db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,NULL,0,NULL,'queued',NULL,NULL,?,?,'[]')",
                       (task_id, project, base, objective, "inspect", now, now))
            self.event(db, task_id, "queued")
            return {"status": "queued", "id": task_id, "base": base, "previous": previous["base"]}
