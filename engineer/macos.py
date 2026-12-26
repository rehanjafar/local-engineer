"""Opt-in macOS check runner for ordinary trusted projects."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

BACKEND = "macos-local"
SANDBOX = Path("/usr/bin/sandbox-exec")


def argv_for(
    command: Sequence[str],
    checkout: Path,
    scratch: Path,
) -> tuple[list[str], dict[str, str]]:
    paths = (
        "/bin",
        "/usr/bin",
        "/usr/lib",
        "/usr/share",
        "/System",
        "/private/preboot",
        "/Library/Apple",
        "/Library/Developer/CommandLineTools",
        "/opt/homebrew/Cellar",
        "/opt/homebrew/opt",
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/local/lib",
        "/private/var/db/timezone",
        str(checkout.resolve()),
        str(scratch.resolve()),
    )
    executable = shutil.which(command[0], path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
    if not executable:
        raise ValueError(f"Check executable not available: {command[0]}")
    read = " ".join(f"(subpath {json.dumps(path)})" for path in paths)
    profile = "\n".join(
        (
            "(version 1)",
            "(deny default)",
            "(allow process-exec process-fork)",
            "(allow sysctl-read file-map-executable process-info*)",
            "(allow signal (target same-sandbox))",
            "(allow file-read-metadata)",
            f'(allow file-read* {read} (literal "/") (literal "/private") (literal "/private/var") '
            '(literal "/Library") (literal "/dev/null") (literal "/dev/zero") '
            '(literal "/dev/random") (literal "/dev/urandom"))',
            f'(allow file-write* (subpath {json.dumps(str(scratch.resolve()))}) (literal "/dev/null"))',
        )
    )
    env = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(scratch.resolve()),
        "TMPDIR": str(scratch.resolve()),
        "CI": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LANG": os.environ.get("LANG") or "en_US.UTF-8",
    }
    return [str(SANDBOX), "-p", profile, executable, *command[1:]], env


def verify(
    root: str | Path,
    base: str,
    edits: Mapping[str, str],
    contracts: Sequence[Sequence[str]],
    directory: Path,
    prepare: Callable[..., Any],
    execute: Callable[..., dict[str, Any]],
    *,
    timeout: float = 90.0,
) -> dict[str, Any]:
    if sys.platform != "darwin" or not SANDBOX.is_file():
        return {"status": "unavailable", "checks": [], "reason": "macOS sandbox-exec is unavailable"}
    results: dict[str, list[dict[str, Any]]] = {}
    warnings: list[str] = []
    try:
        for phase, replacements in (("baseline", {}), ("checks", edits)):
            target = directory / phase
            phase_warnings = prepare(root, base, target, allow_safe_symlinks=True)
            if phase == "baseline" and isinstance(phase_warnings, list):
                warnings.extend(phase_warnings)
            for name, content in replacements.items():
                file_path = target / name
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_bytes(content.encode("utf-8"))
            outcomes: list[dict[str, Any]] = []
            for index, command in enumerate(contracts):
                scratch = directory / f"{phase}-temp-{index}"
                scratch.mkdir()
                argv, env = argv_for(command, target, scratch)
                outcome = execute(argv, timeout, cwd=target, env=env, apply_rlimits=True)
                if "sandbox_apply:" in outcome["output"] or (
                    outcome["exit"] == -6 and not outcome["output"]
                ):
                    return {
                        "status": "unavailable",
                        "checks": [],
                        "reason": "macOS could not launch the check in the restricted profile",
                    }
                outcomes.append({"index": index, **outcome})
            results[phase] = outcomes
    except (ValueError, OSError) as exc:
        return {"status": "unavailable", "checks": [], "reason": str(exc)}
    payload: dict[str, Any] = {
        "status": "passed" if all(item["exit"] == 0 for item in results["checks"]) else "failed",
        "backend": BACKEND,
        **results,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
