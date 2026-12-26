from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import signal
import stat
import subprocess
import time
import zipfile
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

from . import macos
from .repo import git, tree_diagnostics

LOCAL_BACKEND = "local-isolated"
DEFAULT_CHECK_TIMEOUT = 90.0
OUTPUT_HEAD_BYTES = 6_000
OUTPUT_TAIL_BYTES = 10_000
MAX_RLIMIT_FSIZE = 128 * 1024 * 1024  # 128 MiB


def check_timeout(override: float | None = None) -> float:
    if override is not None:
        return override
    raw = os.environ.get("ENGINEER_CHECK_TIMEOUT")
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_CHECK_TIMEOUT


def _read_bounded_output(stream: Any) -> str:
    size = stream.tell()
    if size <= OUTPUT_HEAD_BYTES + OUTPUT_TAIL_BYTES:
        stream.seek(0)
        return bytes(stream.read()).decode("utf-8", errors="replace")
    stream.seek(0)
    head = bytes(stream.read(OUTPUT_HEAD_BYTES)).decode("utf-8", errors="replace")
    omitted = size - OUTPUT_HEAD_BYTES - OUTPUT_TAIL_BYTES
    stream.seek(size - OUTPUT_TAIL_BYTES)
    tail = bytes(stream.read()).decode("utf-8", errors="replace")
    return f"{head}\n... [{omitted} bytes omitted] ...\n{tail}"


def _make_rlimit_preexec(cpu_seconds: int) -> Any:
    if os.name != "posix":
        return None
    import resource

    def _apply() -> None:
        os.setsid()
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            target = cpu_seconds if hard == resource.RLIM_INFINITY else min(cpu_seconds, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (target, hard))
        except (OSError, ValueError):
            pass
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            target_f = MAX_RLIMIT_FSIZE if hard == resource.RLIM_INFINITY else min(MAX_RLIMIT_FSIZE, hard)
            resource.setrlimit(resource.RLIMIT_FSIZE, (target_f, hard))
        except (OSError, ValueError):
            pass

    return _apply


def execute(
    argv: Sequence[str],
    seconds: float,
    *,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    apply_rlimits: bool = False,
) -> dict[str, Any]:
    started = time.monotonic()
    timed_out = False
    with TemporaryFile() as output:
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": output,
            "stderr": subprocess.STDOUT,
            "cwd": cwd,
            "env": dict(env) if env is not None else None,
        }
        if os.name == "posix":
            if apply_rlimits:
                popen_kwargs["preexec_fn"] = _make_rlimit_preexec(max(10, int(seconds) + 5))
            else:
                popen_kwargs["start_new_session"] = True
        elif os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        process = subprocess.Popen(list(argv), **popen_kwargs)

        def stop() -> None:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                elif os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        check=False,
                    )
                    process.kill()
                else:
                    process.kill()
            except (ProcessLookupError, OSError, subprocess.SubprocessError):
                pass
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)

        code: int | None
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            stop()
            code = None
            timed_out = True
        except KeyboardInterrupt:
            stop()
            raise
        return {
            "exit": code,
            "timed_out": timed_out,
            "duration_seconds": round(time.monotonic() - started, 3),
            "output": _read_bounded_output(output),
        }


def prepare(root: str | Path, base: str, target: Path, *, allow_safe_symlinks: bool = False) -> list[str]:
    """Extract a clean, verified snapshot of a pinned commit. Returns any snapshot warnings."""
    target.mkdir()
    warnings: list[str] = []
    diag = tree_diagnostics(root, base)
    if diag["submodules"]:
        warnings.append(
            f"Repository contains {len(diag['submodules'])} git submodule(s) "
            f"({', '.join(diag['submodules'][:4])}) which are not populated in isolated snapshots."
        )

    archive = git(root, "archive", "--format=zip", base)
    with zipfile.ZipFile(BytesIO(archive)) as source:
        if sum(entry.file_size for entry in source.infolist()) > 200_000_000:
            raise ValueError("Repository snapshot exceeds verification size limit")
        seen: set[str] = set()
        for entry in source.infolist():
            is_symlink = (entry.external_attr >> 16) & 0o170000 == 0o120000
            name = entry.filename.rstrip("/")
            rel = Path(name)
            if (
                not rel.parts
                or rel.is_absolute()
                or ".." in rel.parts
                or "\\" in name
                or ":" in name
                or name.casefold() in seen
            ):
                raise ValueError("Unsafe or ambiguous repository path")
            seen.add(name.casefold())
            if is_symlink:
                if not allow_safe_symlinks:
                    raise ValueError("Verification snapshot contains a symbolic link")
                link_target = source.read(entry).decode("utf-8", errors="strict")
                if link_target.startswith("/") or "\\" in link_target:
                    raise ValueError("Verification snapshot contains an escaping symbolic link")
                resolved = (target / rel.parent / link_target).resolve()
                if not resolved.is_relative_to(target.resolve()):
                    raise ValueError("Verification snapshot contains an escaping symbolic link")
                warnings.append(f"Skipped intra-repo symlink in snapshot: {name}")
                continue
            if entry.is_dir():
                (target / rel).mkdir(parents=True, exist_ok=True)
            else:
                path = target / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source.read(entry))
                if (entry.external_attr >> 16) & 0o100:
                    path.chmod(0o755)
    return warnings


def _set_tree_readonly(directory: Path) -> None:
    if os.name != "posix":
        return
    for root_dir, dirs, files in os.walk(directory, topdown=False):
        root_path = Path(root_dir)
        for fname in files:
            fpath = root_path / fname
            mode = stat.S_IMODE(fpath.stat().st_mode)
            fpath.chmod(mode & ~0o222)
        for dname in dirs:
            dpath = root_path / dname
            dpath.chmod(0o555)
    directory.chmod(0o555)


def _restore_tree_writable(directory: Path) -> None:
    if os.name != "posix" or not directory.exists():
        return
    for root_dir, dirs, files in os.walk(directory, topdown=True):
        root_path = Path(root_dir)
        with contextlib.suppress(OSError):
            root_path.chmod(0o755)
        for dname in dirs:
            with contextlib.suppress(OSError):
                (root_path / dname).chmod(0o755)
        for fname in files:
            fpath = root_path / fname
            try:
                mode = stat.S_IMODE(fpath.stat().st_mode)
                fpath.chmod(mode | 0o200)
            except OSError:
                pass


def _verify_local_isolated(
    root: str | Path,
    base: str,
    edits: Mapping[str, str],
    contracts: Sequence[Sequence[str]],
    directory: Path,
    timeout: float,
) -> dict[str, Any]:
    """Cross-platform isolated subprocess runner with read-only snapshot, clean env, and rlimits."""
    results: dict[str, list[dict[str, Any]]] = {}
    warnings: list[str] = []
    targets: list[Path] = []
    try:
        for phase, replacements in (("baseline", {}), ("checks", edits)):
            target = directory / phase
            targets.append(target)
            phase_warnings = prepare(root, base, target, allow_safe_symlinks=True)
            if phase == "baseline":
                warnings.extend(phase_warnings)
            for name, content in replacements.items():
                file_path = target / name
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_bytes(content.encode("utf-8"))
            _set_tree_readonly(target)
            outcomes: list[dict[str, Any]] = []
            for index, command in enumerate(contracts):
                scratch = directory / f"{phase}-temp-{index}"
                scratch.mkdir()
                base_env = {
                    key: os.environ[key]
                    for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT")
                    if key in os.environ
                }
                base_env.update(
                    HOME=str(scratch.resolve()),
                    USERPROFILE=str(scratch.resolve()),
                    TMPDIR=str(scratch.resolve()),
                    TEMP=str(scratch.resolve()),
                    TMP=str(scratch.resolve()),
                    CI="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTHONNOUSERSITE="1",
                )
                outcome = execute(command, timeout, cwd=target, env=base_env, apply_rlimits=True)
                outcomes.append({"index": index, **outcome})
            results[phase] = outcomes
    except (ValueError, OSError) as exc:
        return {"status": "unavailable", "checks": [], "reason": str(exc)}
    finally:
        for target in targets:
            _restore_tree_writable(target)
    payload: dict[str, Any] = {
        "status": "passed" if all(item["exit"] == 0 for item in results["checks"]) else "failed",
        "backend": LOCAL_BACKEND,
        **results,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload


def _remove_container_safe(container: str) -> None:
    """Remove a Docker container while shielding cleanup from duplicate termination signals."""
    old_sigint = None
    old_sigterm = None
    if os.name == "posix":
        try:
            old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            old_sigterm = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except ValueError:
            pass
    try:
        execute(["docker", "rm", "-f", container], 8)
    finally:
        if old_sigint is not None:
            signal.signal(signal.SIGINT, old_sigint)
        if old_sigterm is not None:
            signal.signal(signal.SIGTERM, old_sigterm)


def verify(
    root: str | Path,
    base: str,
    edits: Mapping[str, str],
    contracts: Sequence[Sequence[str]],
    image: str | None,
    directory: Path,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    if not contracts:
        return {"status": "unconfigured", "checks": []}
    seconds = check_timeout(timeout)
    if image == LOCAL_BACKEND:
        return _verify_local_isolated(root, base, edits, contracts, directory, seconds)
    if image == macos.BACKEND:
        return macos.verify(root, base, edits, contracts, directory, prepare, execute, timeout=seconds)
    if not image or not shutil.which("docker") or "," in str(directory):
        return {
            "status": "unavailable",
            "checks": [],
            "reason": "A local Docker image and Docker are required",
        }
    inspected = execute(["docker", "image", "inspect", "--format", "{{.Id}}", image], 12)
    image_id = inspected["output"].strip()
    if inspected["exit"] != 0 or not image_id.startswith("sha256:"):
        return {
            "status": "unavailable",
            "checks": [],
            "reason": "Configured Docker image is unavailable locally",
        }

    warnings: list[str] = []

    def run_phase(phase: str, replacements: Mapping[str, str]) -> list[dict[str, Any]]:
        target = directory / phase
        phase_warnings = prepare(root, base, target, allow_safe_symlinks=True)
        if phase == "baseline":
            warnings.extend(phase_warnings)
        for name, content in replacements.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
        results: list[dict[str, Any]] = []
        for i, command in enumerate(contracts):
            container = "engineer-" + secrets.token_hex(8)
            argv = [
                "docker",
                "run",
                "--rm",
                "--name",
                container,
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=128",
                "--memory=2g",
                "--cpus=2",
                "--user=65534:65534",
                "--log-driver=none",
                "--tmpfs",
                "/tmp:size=256m",
                "--mount",
                f"type=bind,src={target},dst=/repo,readonly",
                "-w",
                "/repo",
                "--env",
                "HOME=/tmp",
                "--env",
                "PYTHONDONTWRITEBYTECODE=1",
                "--entrypoint",
                command[0],
                image_id,
                *command[1:],
            ]
            try:
                result = execute(argv, seconds)
            finally:
                _remove_container_safe(container)
            results.append({"index": i, **result})
        return results

    baseline = run_phase("baseline", {})
    candidate = run_phase("candidate", edits)
    outcome: dict[str, Any] = {
        "status": "passed" if all(r["exit"] == 0 for r in candidate) else "failed",
        "image": image_id,
        "baseline": baseline,
        "checks": candidate,
    }
    if warnings:
        outcome["warnings"] = warnings
    return outcome
