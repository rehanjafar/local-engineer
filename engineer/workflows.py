"""Project discovery and explicitly requested checks of committed code."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import tomllib
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import checks, repo

OBJECTIVES = {
    "bug": "Find the smallest fix for this behavior. Keep public interfaces and unrelated code unchanged.",
    "ui": (
        "Trace the affected component, styles and interaction. Preserve the project's visual language. "
        "Identify what needs desktop and mobile browser verification."
    ),
    "refactor": "Preserve behavior and public interfaces. Change only the code needed for this refactor.",
    "review": "Review the relevant committed code. Report concrete issues with file paths, impact and a way to verify each one.",
}


def inspect(directory: str | Path) -> dict[str, Any]:
    root = Path(os.fsdecode(repo.git(directory, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve()
    base = repo.revision(root)
    tracked = repo.tree(root, base)
    commands: dict[str, list[str]] = {}
    stacks: list[str] = []
    separate_setup: list[str] = []
    profile: dict[str, Any] = {
        "root": str(root),
        "base": base,
        "stacks": stacks,
        "package_manager": None,
        "commands": commands,
        "separate_setup": separate_setup,
        "tracked_files": len(tracked),
    }

    def metadata(name: str) -> str:
        if name not in tracked:
            return ""
        return repo.read_blob(root, base, name)

    if "package.json" in tracked:
        try:
            package = json.loads(metadata("package.json"))
            if not isinstance(package, dict):
                package = {}
        except ValueError:
            package = {}
            separate_setup.append("package.json could not be parsed as valid JSON.")
        raw_deps = package.get("dependencies")
        deps: dict[str, Any] = raw_deps if isinstance(raw_deps, dict) else {}
        raw_dev_deps = package.get("devDependencies")
        dev_deps: dict[str, Any] = raw_dev_deps if isinstance(raw_dev_deps, dict) else {}
        libraries = set(deps) | set(dev_deps)
        stacks.append("Next.js" if "next" in libraries else "React" if "react" in libraries else "Node.js")
        raw_pm = package.get("packageManager", "")
        manager = raw_pm.partition("@")[0] if isinstance(raw_pm, str) else ""
        if manager not in {"npm", "pnpm", "yarn", "bun"}:
            manager = next(
                (
                    m
                    for m, lock in (
                        ("pnpm", "pnpm-lock.yaml"),
                        ("yarn", "yarn.lock"),
                        ("bun", "bun.lock"),
                        ("bun", "bun.lockb"),
                    )
                    if lock in tracked
                ),
                "npm",
            )
        profile["package_manager"] = manager
        raw_scripts = package.get("scripts")
        scripts: dict[str, Any] = raw_scripts if isinstance(raw_scripts, dict) else {}
        for name in ("test", "lint", "typecheck", "build", "test:e2e"):
            if name in scripts:
                commands[name] = [manager, "run", name]
        if libraries:
            separate_setup.append("JavaScript checks may require installed dependencies in the isolated workspace.")
    if "pyproject.toml" in tracked or any(name.endswith(".py") for name in tracked):
        stacks.append("Python")
        try:
            raw_pyproject = metadata("pyproject.toml")
            config = tomllib.loads(raw_pyproject) if raw_pyproject else {}
        except tomllib.TOMLDecodeError:
            config = {}
            separate_setup.append("pyproject.toml could not be parsed as valid TOML.")
        tool = config.get("tool", {})
        if isinstance(tool, dict) and ("pytest" in tool or "pytest.ini" in tracked):
            commands["python-test"] = [sys.executable, "-m", "pytest", "-q"]
        elif any(Path(name).name.startswith("test_") and name.endswith(".py") for name in tracked):
            command = [sys.executable, "-m", "unittest", "discover"]
            if any(name.startswith("tests/") and name.endswith(".py") for name in tracked):
                command.extend(["-s", "tests"])
            commands["python-test"] = command
    if any(name.endswith(".rkt") for name in tracked):
        stacks.append("Racket")
        separate_setup.append(
            "Use the course's DrRacket language and check-expect runner for student-language files."
        )
    profile["project_guidance"] = [
        name
        for name in ("AGENTS.md", "README.md", "CONTRIBUTING.md", "docs/PRODUCT_BRIEF.md", "docs/INTEGRATIONS.md")
        if name in tracked
    ]
    profile["missing_runtimes"] = sorted({cmd[0] for cmd in commands.values() if not shutil.which(cmd[0])})
    return profile


def _validate_node_modules_symlinks(installed: Path) -> None:
    resolved_root = installed.resolve()
    for root_dir, dirs, files in os.walk(installed, followlinks=False):
        root_path = Path(root_dir)
        for entry in (*dirs, *files):
            candidate = root_path / entry
            if candidate.is_symlink():
                target = candidate.resolve()
                if not target.is_relative_to(resolved_root):
                    raise ValueError(f"Refusing to copy node_modules symlink escaping dependency tree: {entry}")


def baseline(
    directory: str | Path,
    check_name: str,
    reuse_deps: bool = False,
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    profile = inspect(directory)
    if check_name not in profile["commands"]:
        raise ValueError(f"Unknown check {check_name!r}. Available: {', '.join(profile['commands']) or 'none'}")
    command = profile["commands"][check_name]
    if not shutil.which(command[0]):
        raise ValueError(f"Runtime is unavailable: {command[0]}")
    start = time.monotonic()
    with TemporaryDirectory(prefix="engineer-baseline-") as temp:
        target = Path(temp) / "project"
        root = Path(profile["root"])
        checks.prepare(root, profile["base"], target, allow_safe_symlinks=True)
        repo.attach_history(root, profile["base"], target)
        if reuse_deps:
            locks = ("package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lock", "bun.lockb")
            for name in ("package.json", *locks):
                if (target / name).is_file() and (
                    not (root / name).is_file() or (target / name).read_bytes() != (root / name).read_bytes()
                ):
                    raise ValueError(f"Working {name} differs from the pinned commit")
            installed = root / "node_modules"
            if not installed.is_dir() or installed.is_symlink():
                raise ValueError("No local node_modules directory to copy")
            _validate_node_modules_symlinks(installed)
            shutil.copytree(
                installed,
                target / "node_modules",
                symlinks=True,
                ignore=shutil.ignore_patterns(".cache"),
            )
        # Runs only on explicit CLI invocation and only against committed project code.
        env = {
            key: os.environ[key]
            for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT")
            if key in os.environ
        }
        scratch = Path(temp) / "home"
        scratch.mkdir()
        env.update(
            HOME=str(scratch),
            USERPROFILE=str(scratch),
            TMPDIR=str(scratch),
            PYTHONDONTWRITEBYTECODE="1",
            CI="1",
        )
        result = checks.execute(command, timeout, cwd=target, env=env, apply_rlimits=True)
    return {
        "base": profile["base"],
        "command": command,
        "copied_installed_dependencies": reuse_deps,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        **result,
    }


def markdown(row: Mapping[str, Any]) -> str:
    result = row["result"] or {}
    verification = result.get("verification", {})
    lines = [
        f"# Task {row['id']}",
        "",
        f"**Status:** {row['status']}",
        f"**Project:** {row['project']}",
        f"**Base commit:** `{row['base']}`",
        "",
        "## Objective",
        "",
        str(row["objective"]),
    ]
    for label, key in (("Model", "model"), ("Findings", "summary"), ("Blocker", "error")):
        if result.get(key):
            lines.extend(["", f"## {label}", "", str(result[key])])
    if row.get("patch_path"):
        lines.extend(["", "## Patch", "", f"`{row['patch_path']}`"])
    if result.get("assignments"):
        lines.extend(["", "## Specialist assignments", ""])
        for job in result["assignments"]:
            lines.append(f"- **{job['role']}** — {job['question']}")
    if result.get("specialists"):
        lines.extend(["", "## Specialist reports"])
        for report in result["specialists"]:
            lines.extend(
                [
                    "",
                    f"### {report['role']} ({report['status']})",
                    "",
                    report.get("summary") or report.get("error", ""),
                ]
            )
            if report.get("sources"):
                lines.extend(["", "Source files supplied: " + ", ".join(report["sources"])])
    if result.get("partial"):
        lines.extend(["", "Some specialist work or synthesis was unavailable. Review the reports above."])
    if verification:
        lines.extend(["", "## Verification", "", verification["status"]])
        if verification.get("reason") and verification["reason"] != result.get("error"):
            lines.extend(["", verification["reason"]])
        for phase in ("baseline", "checks"):
            for i, entry in enumerate(verification.get(phase, []), 1):
                output = entry.get("output", "")
                longest = max((len(match[0]) for match in re.finditer(r"`+", output)), default=0)
                fence = "`" * max(3, longest + 1)
                lines.extend(["", f"### {phase.title()} {i} · exit {entry['exit']}", "", fence, output, fence])
    return "\n".join(lines)
