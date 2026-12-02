"""Model-independent chat history, optionally replicated as individual files."""
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from .store import home


def atomic_json(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name("." + uuid4().hex)
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                   "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
    os.replace(temporary, path)


def folder(state=None):
    state = state if state is not None else home()
    config = state / "memory-folder.json"
    if config.is_file():
        shared = Path(json.loads(config.read_text(encoding="utf-8"))["folder"])
        if not shared.is_dir():
            raise ValueError("Your shared memory folder is unavailable.")
        return shared / "engineer-chat-v1"
    return state / "chat-v1"


def configure(path):
    path = path.expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Select an existing synced folder.")
    destination = path / "engineer-chat-v1"
    previous = folder()
    if previous != destination:
        for _, filename, event in events(previous):
            target = destination / filename
            if not target.exists():
                atomic_json(target, event)
        atomic_json(home() / "memory-folder.json", {"folder": str(path)})
    return destination


def events(directory):
    rows = []
    for path in directory.glob("*.json"):
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            stamp = event["time"]
            if type(stamp) is not int:
                continue
            if event["kind"] == "clear" or (event["kind"] == "turn"
                    and isinstance(event["question"], str) and isinstance(event["answer"], str)):
                rows.append((stamp, path.name, event))
        except (ValueError, KeyError, OSError, TypeError):
            continue
    return sorted(rows)


def snapshot(directory=None):
    if directory is None:
        directory = folder()
    rows = events(directory)
    cutoff = max((stamp for stamp, _, event in rows if event["kind"] == "clear"), default=0)
    turns = [{"question": event["question"], "answer": event["answer"]}
             for stamp, _, event in rows if stamp > cutoff and event["kind"] == "turn"]
    return turns[-16:]


def save(directory, stamp, question, answer):
    atomic_json(directory / f"{stamp}-{uuid4().hex}.json",
                {"kind": "turn", "time": stamp, "question": question, "answer": answer})


def clear():
    directory = folder()
    stamp = time.time_ns()
    atomic_json(directory / f"{stamp}-{uuid4().hex}.json", {"kind": "clear", "time": stamp})
    for old, filename, event in events(directory):
        if old <= stamp and event["kind"] == "turn":
            (directory / filename).unlink(missing_ok=True)
