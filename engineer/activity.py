"""Read a coarse task state for the desktop companion without opening task content."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing

from .store import home


def current() -> str:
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
        if phase in {"checking", "coding"}:
            return str(phase)
        return {
            "check": "checking",
            "inspect": "searching",
            "edit": "coding",
            "manage": "planning",
        }.get(str(mode), "thinking")
    if time.time() - float(updated) > 12:
        return "idle"
    return "failed" if status in {"blocked", "failed"} else "done"
