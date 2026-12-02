#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH
if ! python3 -I -c 'import sys, tomllib; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
    printf '%s\n' 'Install Python 3.11 or newer before setting up Engineer Mini.' >&2
    exit 1
fi
python3 -B - <<'PY'
"""Install the native Mini and the portable toolkit on this Mac."""
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
from uuid import uuid4
from tempfile import TemporaryDirectory
from engineer.portable import TOOLKIT_FILES

source = Path.cwd()
home = Path.home()
app = home / "Library/Application Support/Local Engineer"
applications = home / "Applications"
target = applications / "Engineer Mini.app"
launcher = home / ".local/bin/engineer"
if launcher.is_symlink() or (launcher.exists() and
        "Local Engineer" not in launcher.read_text(encoding="utf-8", errors="replace")):
    raise SystemExit("An unrelated launcher uses the engineer name.")
if target.exists():
    with (target / "Contents/Info.plist").open("rb") as info:
        if plistlib.load(info).get("CFBundleIdentifier") != "local.engineer.mini" or target.is_symlink():
            raise SystemExit("An unrelated app uses the Engineer Mini name.")
applications.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix=".engineer-mini-", dir=applications) as temporary:
    candidate = Path(temporary) / target.name
    binary = candidate / "Contents/MacOS/EngineerMini"
    binary.parent.mkdir(parents=True)
    plist = {"CFBundlePackageType": "APPL", "CFBundleExecutable": "EngineerMini",
             "CFBundleIdentifier": "local.engineer.mini", "CFBundleName": "Engineer Mini",
             "CFBundleVersion": "7", "CFBundleShortVersionString": "1.6",
             "NSHighResolutionCapable": True, "LSUIElement": True}
    (candidate / "Contents/Info.plist").write_bytes(plistlib.dumps(plist))
    shutil.copytree(source / "mac/snoopy", candidate / "Contents/Resources/Snoopy")
    subprocess.run(["/usr/bin/swiftc", "-swift-version", "5", "-O", str(source / "mac/EngineerMini.swift"),
                    "-o", str(binary)], check=True)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(candidate)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(candidate)], check=True)
    if source != app:
        toolkit = [source / name for name in TOOLKIT_FILES]
        toolkit.extend((source / "engineer").glob("*.py"))
        toolkit.extend(file for file in (source / "mac").rglob("*") if file.is_file())
        for file in toolkit:
            final = app / file.relative_to(source)
            final.parent.mkdir(parents=True, exist_ok=True)
            stage = final.with_name(final.name + ".mini-stage")
            shutil.copy2(file, stage)
            os.replace(stage, final)
    launcher.parent.mkdir(parents=True, exist_ok=True)
    staged_launcher = launcher.with_name(launcher.name + ".mini-stage")
    shutil.copy2(app / "engineer-launcher", staged_launcher)
    staged_launcher.chmod(0o755)
    os.replace(staged_launcher, launcher)
    backup = None
    if target.exists():
        backup = app / "Backups" / uuid4().hex / target.name
        backup.parent.mkdir(parents=True)
        target.rename(backup)
    try:
        candidate.rename(target)
    except OSError:
        if backup is not None:
            backup.rename(target)
        raise
print(f"Installed {target}")
PY
