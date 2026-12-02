"""Read a coarse task state for the desktop companion without opening task content."""
import sqlite3
from contextlib import closing
import time

from .store import home


def current():
    path = home() / "state.sqlite3"
    if not path.is_file():
        return "idle"
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            row = db.execute(
                "SELECT mode,status,updated,json_extract(result,'$.phase') FROM tasks "
                "WHERE status IN ('running','completed','review','verified','blocked','failed') "
                "ORDER BY (status='running') DESC,updated DESC LIMIT 1"
            ).fetchone()
    except sqlite3.Error:
        return "idle"
    if not row:
        return "idle"
    mode, status, updated, phase = row
    if status == "running":
        return phase if phase in {"checking", "coding"} else {
            "check": "checking", "inspect": "searching", "edit": "coding", "manage": "planning",
        }.get(mode, "thinking")
    if time.time() - updated > 12:
        return "idle"
    return "failed" if status in {"blocked", "failed"} else "done"
