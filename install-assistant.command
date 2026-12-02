#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
python3 -B - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

home = Path.home()
source = Path.cwd()
app = home / "Library/Application Support/Local Engineer"
launcher = home / ".local/bin/engineer"
shortcut = home / "Applications/Local Engineer Assistant.app"
if not launcher.is_file() or not (app / "engineer/__main__.py").is_file():
    raise SystemExit("The existing Engineer installation was not found.")
shortcut.parent.mkdir(parents=True, exist_ok=True)
script = """on run
    set launcherPath to (POSIX path of (path to home folder)) & ".local/bin/engineer"
    try
        do shell script ((quoted form of launcherPath) & " assistant")
    on error errMsg
        display dialog errMsg with title "Local Engineer Assistant" buttons {"Close"} default button "Close"
    end try
end run
"""
with TemporaryDirectory(prefix=".engineer-assistant-", dir=shortcut.parent) as work:
    candidate = Path(work) / shortcut.name
    if not shortcut.exists():
        subprocess.run(["/usr/bin/osacompile", "-o", str(candidate), "-e", script], check=True)
    for name in ("engineer/assistant.py", "engineer/memory.py", "engineer/activity.py", "engineer/__main__.py", "README.md"):
        target = app / name
        staged = target.with_name(target.name + ".assistant-stage")
        shutil.copy2(source / name, staged)
        os.replace(staged, target)
    staged_launcher = launcher.with_name(launcher.name + ".assistant-stage")
    shutil.copy2(source / "engineer-launcher", staged_launcher)
    os.replace(staged_launcher, launcher)
    if candidate.exists() and not shortcut.exists():
        candidate.rename(shortcut)
print("Installed Local Engineer Assistant. Find it in Spotlight, or run engineer assistant.")
PY
