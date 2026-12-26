from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import zipfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from . import memory
from .repo import digest
from .store import Store

TOOLKIT_FILES = (
    "README.md",
    "start-macos.command",
    "start-windows.cmd",
    "engineer-launcher",
    "install-mini.command",
    "install-assistant.command",
    "install-windows-worker.ps1",
)
MEMORY_FILE = r"chat-v1/[0-9]+-[0-9a-f]{32}\.json"


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def age_command(*arguments: str, output: Any) -> None:
    executable = shutil.which("age")
    if executable is None:
        raise ValueError("Install age and add it to PATH to use encrypted checkpoints.")
    result = subprocess.run([executable, *arguments], stdout=output, check=False)
    if result.returncode:
        raise ValueError("age could not complete the checkpoint operation.")


def export(
    store: Store,
    destination: Path,
    *,
    recipient: str | None = None,
    include_history: bool = False,
) -> Path:
    destination = destination.resolve()
    encrypted = destination.suffix.lower() == ".age"
    if (recipient or include_history) and not encrypted:
        raise ValueError("Use an .age filename to encrypt to a recipient or include chat history.")
    if destination.exists():
        raise ValueError("Checkpoint already exists. Use a new generation filename.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".partial")
    with TemporaryDirectory() as temp:
        db_path = Path(temp) / "state.sqlite3"
        with store.db() as source, closing(sqlite3.connect(db_path)) as backup, backup:
            source.backup(backup)
            backup.execute("UPDATE projects SET path='', checks='[]', image=NULL")
            backup.execute(
                "UPDATE tasks SET status='blocked', token=NULL, result=? WHERE status='running'",
                (json.dumps({"error": "Interrupted by handoff; requeue to rerun"}),),
            )
            patches: list[Path] = []
            manifests: list[Path] = []
            for (raw,) in backup.execute("SELECT result FROM tasks WHERE result IS NOT NULL"):
                value = json.loads(raw)
                if "patch" in value:
                    name = value["patch"]
                    if not re.fullmatch(r"[0-9a-f]{12}-[0-9a-f]{32}\.patch", name):
                        raise ValueError("Invalid patch reference")
                    patch = store.home / "patches" / name
                    if file_digest(patch) != value["sha256"]:
                        raise ValueError(f"Patch checksum changed: {name}")
                    patches.append(patch)
                if "manifest" in value:
                    mname = value["manifest"]
                    if not re.fullmatch(r"[0-9a-f]{12}-[0-9a-f]{32}\.manifest\.json", mname):
                        raise ValueError("Invalid manifest reference")
                    mpath = store.home / "manifests" / mname
                    if mpath.is_file():
                        if value.get("manifest_sha256") and file_digest(mpath) != value["manifest_sha256"]:
                            raise ValueError(f"Manifest checksum changed: {mname}")
                        manifests.append(mpath)
        files: dict[str, Path] = {
            "state.sqlite3": db_path,
            **{f"patches/{p.name}": p for p in patches},
            **{f"manifests/{m.name}": m for m in manifests},
        }
        if include_history:
            directory = Path(temp) / "chat-v1"
            directory.mkdir()
            history = memory.events(memory.folder(store.home))
            clear = next((row for row in reversed(history) if row[2]["kind"] == "clear"), None)
            cutoff = clear[0] if clear else 0
            recent = [row for row in history if row[0] > cutoff and row[2]["kind"] == "turn"][-16:]
            if clear:
                recent.insert(0, clear)
            for _, name, entry in recent:
                relative = f"chat-v1/{name}"
                if not re.fullmatch(MEMORY_FILE, relative):
                    raise ValueError("Unsupported chat history filename")
                path = directory / name
                path.write_text(json.dumps(entry), encoding="utf-8")
                files[relative] = path
        archive = Path(temp) / "checkpoint.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, path in files.items():
                bundle.write(path, name)
            bundle.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "version": 2 if include_history else 1,
                        "files": {key: file_digest(path) for key, path in files.items()},
                    }
                ),
            )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        output = os.fdopen(os.open(staging, flags, 0o600), "wb")
        try:
            with output:
                if encrypted:
                    options = ["--encrypt", "--recipient=" + recipient] if recipient else ["--passphrase"]
                    age_command(*options, str(archive), output=output)
                else:
                    with archive.open("rb") as src_stream:
                        shutil.copyfileobj(src_stream, output)
                output.flush()
                os.fsync(output.fileno())
            if destination.exists():
                raise ValueError("Destination was created while exporting")
            staging.rename(destination)
        finally:
            staging.unlink(missing_ok=True)
    return destination


def restore(source: Path, destination: Path, *, identity: Path | None = None) -> Path:
    if destination.exists():
        raise ValueError("Restore requires a fresh state directory")
    source = source.resolve(strict=True)
    encrypted = source.suffix.lower() == ".age"
    if identity and not encrypted:
        raise ValueError("An age identity can only be used with an .age checkpoint.")
    if source.stat().st_size > 210_000_000:
        raise ValueError("Checkpoint is larger than the restore limit")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp, TemporaryDirectory() as scratch:
        stage = Path(temp) / "state"
        stage.mkdir(mode=0o700)
        (stage / "patches").mkdir(mode=0o700)
        if encrypted:
            plaintext = Path(scratch) / "checkpoint.zip"
            options = ["--identity=" + str(identity.resolve(strict=True))] if identity else []
            with plaintext.open("xb") as output:
                age_command("--decrypt", *options, str(source), output=output)
            source = plaintext
        with zipfile.ZipFile(source) as bundle:
            entries = bundle.infolist()
            if sum(entry.file_size for entry in entries) > 200_000_000:
                raise ValueError("Checkpoint is larger than the restore limit")
            manifest = json.loads(bundle.read("manifest.json"))
            files = manifest["files"]
            actual = [entry.filename for entry in entries]
            version = manifest["version"]
            if (
                not isinstance(files, dict)
                or version not in ({1, 2} if encrypted else {1})
                or len(set(actual)) != len(actual)
                or set(actual) != set(files) | {"manifest.json"}
                or "state.sqlite3" not in files
            ):
                raise ValueError("Invalid checkpoint manifest")
            for name, expected in files.items():
                supported = (
                    name == "state.sqlite3"
                    or bool(re.fullmatch(r"patches/[0-9a-f]{12}-[0-9a-f]{32}\.patch", name))
                    or bool(re.fullmatch(r"manifests/[0-9a-f]{12}-[0-9a-f]{32}\.manifest\.json", name))
                    or (version == 2 and bool(re.fullmatch(MEMORY_FILE, name)))
                )
                if not supported:
                    raise ValueError("Unsupported checkpoint path")
                content = bundle.read(name)
                if digest(content) != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(content)
        with closing(sqlite3.connect(stage / "state.sqlite3")) as db, db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Database integrity check failed")
            db.execute("SELECT id,status FROM tasks LIMIT 1")
            db.execute("UPDATE projects SET path='', checks='[]', image=NULL")
        stage.rename(destination)
    return destination


def copy_model(source: Path, destination: Path, tag: str) -> dict[str, Any]:
    # Explicit local model export. Preserve Ollama's manifest/blob store format.
    parts = tag.split("/")
    if len(parts) not in {1, 2}:
        raise ValueError("Use model:tag or namespace/model:tag")
    namespace = parts[0] if len(parts) == 2 else "library"
    name, _, version = parts[-1].partition(":")
    version = version or "latest"
    if any(not re.fullmatch(r"[a-zA-Z0-9_][\w.-]*", part) for part in (namespace, name, version)):
        raise ValueError("Unsupported model tag")
    if "cloud" in tag.lower():
        raise ValueError("Select a local model")
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination model stores must differ")
    rel = Path("manifests", "registry.ollama.ai", namespace, name, version)
    manifest_data = (source / rel).read_bytes()
    manifest = json.loads(manifest_data)
    copied = 0
    layers = [manifest["config"], *manifest["layers"]]
    for layer in layers:
        identifier = layer["digest"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", identifier):
            raise ValueError("Unsupported blob digest")
        filename = identifier.replace(":", "-")
        origin = source / "blobs" / filename
        target = destination / "blobs" / filename
        if target.is_file() and file_digest(target) == identifier[7:]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(f".{uuid4().hex}.partial")
        try:
            with origin.open("rb") as src, partial.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            if file_digest(partial) != identifier[7:]:
                raise ValueError(f"Model blob checksum mismatch: {filename}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        copied += target.stat().st_size
    output = destination / rel
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.name}.{uuid4().hex}.partial")
    try:
        with partial.open("xb") as stream:
            stream.write(manifest_data)
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return {"model": tag, "copied_bytes": copied, "manifest": str(output)}


def install_windows(destination: Path) -> dict[str, Any]:
    """Install a stationary Windows launcher and module without starting a worker."""
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new toolkit directory; no Windows install was replaced")
    destination.parent.mkdir(parents=True, exist_ok=True)
    origin = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix=".local-engineer-", dir=destination.parent) as temp:
        stage = Path(temp) / "toolkit"
        stage.mkdir()
        shutil.copytree(
            origin / "engineer",
            stage / "engineer",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copy2(origin / "start-windows.cmd", stage / "engineer.cmd")
        shutil.copy2(origin / "install-windows-worker.ps1", stage / "install-windows-worker.ps1")
        shutil.copy2(origin / "README.md", stage / "README.md")
        if destination.exists() or destination.is_symlink():
            raise ValueError("Another toolkit appeared at the destination; nothing was overwritten")
        stage.rename(destination)
    return {"launcher": str(destination / "engineer.cmd"), "startup_worker_installed": False}


def install_usb(
    volume: Path,
    model_source: Path,
    tag: str | None = None,
    min_free: int = 12_000_000_000,
) -> dict[str, Any]:
    volume = volume.resolve(strict=True)
    if not volume.is_dir():
        raise ValueError("Select a mounted drive directory")
    target = volume / "LocalEngineering"
    if target.exists():
        raise ValueError("LocalEngineering already exists on the selected drive")
    origin = Path(__file__).resolve().parents[1]
    if volume == origin or volume in origin.parents:
        raise ValueError("Run the installer from the host copy")
    reserve = min_free
    if tag:
        components = tag.split("/")
        namespace = components[0] if len(components) == 2 else "library"
        name, _, version = components[-1].partition(":")
        version = version or "latest"
        if len(components) > 2 or any(
            not re.fullmatch(r"[a-zA-Z0-9_][\w.-]*", part) for part in (namespace, name, version)
        ):
            raise ValueError("Unsupported local model tag")
        spec = model_source / "manifests" / "registry.ollama.ai" / namespace / name / version
        manifest = json.loads(spec.read_bytes())
        sizes = {item["digest"]: item["size"] for item in [manifest["config"], *manifest["layers"]]}
        reserve += sum(sizes.values())
    if shutil.disk_usage(volume).free < reserve + 5_000_000:
        raise ValueError("Insufficient space for the bundle and normal-storage reservation")
    stage = volume / f".LocalEngineering-{uuid4().hex}.partial"
    stage.mkdir()
    try:
        shutil.copytree(
            origin / "engineer",
            stage / "engineer",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        for name in TOOLKIT_FILES:
            shutil.copy2(origin / name, stage / name)
        shutil.copytree(origin / "mac", stage / "mac")
        tool_files = {
            path.relative_to(stage).as_posix(): file_digest(path)
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        (stage / "bundle.json").write_text(
            json.dumps({"version": 1, "files": tool_files}, indent=2),
            encoding="utf-8",
        )
        if tag:
            copy_model(model_source, stage / "models", tag)
        if target.exists():
            raise ValueError("The destination appeared during installation")
        stage.rename(target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"destination": str(target), "model": tag, "free_bytes": shutil.disk_usage(volume).free}


def verify_usb(directory: Path) -> dict[str, Any]:
    directory = directory.resolve(strict=True)
    manifest = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    if not isinstance(files, dict) or manifest["version"] != 1 or not set(TOOLKIT_FILES) <= files.keys():
        raise ValueError("Invalid toolkit bundle manifest")
    for name, checksum in files.items():
        relative = Path(name)
        path = (directory / relative).resolve()
        if (
            relative.is_absolute()
            or not path.is_relative_to(directory)
            or not path.is_file()
            or file_digest(path) != checksum
        ):
            raise ValueError(f"Missing or changed toolkit file: {name}")
    return {"directory": str(directory), "verified_files": len(files)}
