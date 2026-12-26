from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

MAX_FILE = 48_000
DEFAULT_GIT_TIMEOUT = 45.0
EXTENSIONS = set(
    [".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx", ".css", ".scss", ".html", ".json", ".md", ".toml", ".go", ".rs", ".rkt", ".sql", ".txt", ".java", ".kt", ".vue", ".svelte"]
)
PROTECTED = {
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "pyproject.toml",
    "uv.lock",
    "tsconfig.json",
    "cargo.toml",
    "cargo.lock",
}

_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)\s*$")


def _git_timeout(override: float | None = None) -> float:
    if override is not None:
        return override
    raw = os.environ.get("ENGINEER_GIT_TIMEOUT")
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_GIT_TIMEOUT


def _run_git(
    root: str | Path,
    args: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    timeout: float | None = None,
) -> bytes:
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_OPTIONAL_LOCKS": "0",
    }
    cmd = [
        "git",
        "--no-pager",
        "-c",
        "core.hooksPath=" + os.devnull,
        "-C",
        str(root),
        *args,
    ]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": env,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    elif os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(cmd, **kwargs)
    try:
        stdout, stderr = proc.communicate(input=input_bytes, timeout=_git_timeout(timeout))
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        proc.wait()
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ValueError(f"Git command timed out: {' '.join(args[:3])}") from exc
        raise
    if proc.returncode:
        raise ValueError(bytes(stderr).decode(errors="replace").strip() or "Git command failed")
    return bytes(stdout)


def git(root: str | Path, *args: str, timeout: float | None = None) -> bytes:
    return _run_git(root, args, timeout=timeout)


def git_with_input(
    root: str | Path,
    input_bytes: bytes,
    *args: str,
    timeout: float | None = None,
) -> bytes:
    return _run_git(root, args, input_bytes=input_bytes, timeout=timeout)


def git_version() -> str | None:
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def revision(root: str | Path) -> str:
    return git(root, "rev-parse", "--verify", "HEAD").decode().strip()


def safe_name(name: str) -> bool:
    p = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (
        p.as_posix() != name
        or p.is_absolute()
        or windows.drive
        or "\\" in name
        or any(
            part.startswith(".")
            or part.rstrip(" .") != part
            or re.search(r'[<>:"|?*\x00-\x1f]', part)
            or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part)
            for part in p.parts
        )
    ):
        return False
    forbidden = ("secret", "credential", "private_key", "id_rsa", "id_ed25519")
    return p.suffix.lower() in EXTENSIONS and not any(x in name.lower() for x in forbidden)


def tree(root: str | Path, base: str) -> dict[str, str]:
    result: dict[str, str] = {}
    entries = git(root, "ls-tree", "-rz", "--full-tree", base).split(b"\0")
    for entry in entries:
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        mode, _kind, _ = meta.split()
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError:
            # Skip non-UTF-8 paths so JSON payloads never crash with surrogates.
            continue
        result[name] = mode.decode()
    return result


def tree_diagnostics(root: str | Path, base: str) -> dict[str, list[str]]:
    submodules: list[str] = []
    symlinks: list[str] = []
    non_utf8: list[str] = []
    entries = git(root, "ls-tree", "-rz", "--full-tree", base).split(b"\0")
    for entry in entries:
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        mode_str = meta.split()[0].decode()
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError:
            non_utf8.append(raw_name.decode("utf-8", errors="replace"))
            continue
        if mode_str == "160000":
            submodules.append(name)
        elif mode_str == "120000":
            symlinks.append(name)
    return {"submodules": submodules, "symlinks": symlinks, "non_utf8": non_utf8}


def working_tree_status(root: str | Path, focus: Sequence[str] = ()) -> dict[str, Any]:
    detached = False
    branch: str | None = None
    try:
        branch = git(root, "symbolic-ref", "-q", "--short", "HEAD").decode().strip()
    except ValueError:
        detached = True

    dirty_files: list[str] = []
    raw_status = git(root, "status", "--porcelain=v1", "-z")
    tokens = raw_status.split(b"\0")
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        idx += 1
        if len(token) < 4:
            continue
        status_code = token[:2].decode(errors="replace")
        path = token[3:].decode("utf-8", errors="replace")
        dirty_files.append(path)
        if status_code[0] in {"R", "C"} or status_code[1] in {"R", "C"}:
            idx += 1  # Skip original path for renames/copies.

    focus_set = set(focus)
    dirty_focus = sorted(path for path in dirty_files if path in focus_set)
    warnings: list[str] = []
    if dirty_focus:
        warnings.append(
            f"Uncommitted local changes exist on focused files ({', '.join(dirty_focus)}); "
            "the task runs against pinned HEAD and the resulting patch may need conflict resolution."
        )
    elif dirty_files:
        warnings.append(
            f"Repository has {len(dirty_files)} uncommitted working-tree change(s); "
            "the task runs strictly against pinned HEAD."
        )
    if detached:
        warnings.append("Repository is in detached HEAD state; commit SHA is pinned directly.")
    return {
        "branch": branch,
        "detached_head": detached,
        "dirty": bool(dirty_files),
        "dirty_count": len(dirty_files),
        "dirty_focus": dirty_focus,
        "warnings": warnings,
    }


def snapshot(root: str | Path, base: str) -> dict[str, str]:
    return {
        name: mode
        for name, mode in tree(root, base).items()
        if mode in {"100644", "100755"} and safe_name(name)
    }


def read_blob_bytes(root: str | Path, base: str, name: str) -> bytes:
    spec = f"{base}:{name}"
    if int(git(root, "cat-file", "-s", spec)) > MAX_FILE:
        raise ValueError(f"File exceeds size limit: {name}")
    return git(root, "cat-file", "blob", spec)


def read_blob(root: str | Path, base: str, name: str) -> str:
    raw = read_blob_bytes(root, base, name)
    if b"\x00" in raw:
        raise ValueError(f"Binary file cannot be edited as text: {name}")
    return raw.decode("utf-8")


def excerpt(source: str, limit: int, terms: set[str]) -> str:
    if len(source) <= limit:
        return source
    lines = source.splitlines()
    prefix_limit = int(limit * 0.55)
    prefix = source[:prefix_limit]
    first_unshown = prefix.count("\n") + 2

    def relevance(line: str) -> tuple[int, bool]:
        lower = line.casefold()
        count = sum(
            term in lower or (len(term) > 4 and term.endswith("s") and term[:-1] in lower)
            for term in terms
        )
        code = "(" in line or "import " in line or "export " in line
        return (count, code)

    candidates = sorted(
        range(first_unshown - 1, len(lines)),
        key=lambda index: relevance(lines[index]),
        reverse=True,
    )
    selected: set[int] = set()
    output = prefix + "\n[Earlier lines omitted or shortened; excerpts below.]"
    for index in candidates:
        if not relevance(lines[index])[0] or index in selected:
            continue
        lo = max(first_unshown - 1, index - 1)
        hi = min(len(lines), index + 2)
        part = f"\n[Lines {lo + 1}–{hi}]\n" + "\n".join(lines[lo:hi])
        if len(output) + len(part) <= limit:
            output += part
            selected.update(range(lo, hi))
        if len(selected) >= 18:
            break
    return output[:limit]


def context(
    root: str | Path,
    base: str,
    names: Mapping[str, str],
    objective: str,
    requested: Sequence[str] = (),
    guidance: Sequence[str] = (),
    ranker: Callable[[str, dict[str, str]], list[str]] | None = None,
) -> dict[str, Any]:
    terms = set(re.findall(r"[a-z][a-z0-9_]{2,}", objective.lower()))
    terms -= {"the", "and", "for", "with", "this", "from", "that"}

    def score(name: str) -> tuple[int, int, str]:
        parts = set(re.findall(r"[a-z][a-z0-9_]{2,}", name.lower()))
        return (-len(terms & parts), -int(Path(name).name.lower().startswith("readme")), name)

    matched: set[str] = set()
    terms_to_search = sorted(terms, key=lambda item: (-len(item), item))[:8]
    if terms_to_search:
        try:
            matches = git(
                root,
                "grep",
                "-l",
                "-z",
                "-i",
                "-F",
                *[arg for term in terms_to_search for arg in ("-e", term)],
                base,
                "--",
            )
            matched = {item.decode(errors="replace").partition(":")[2] for item in matches.split(b"\0")}
        except ValueError:
            pass
    ranked = sorted(names, key=lambda name: (score(name)[0], name not in matched, *score(name)[1:]))
    retrieval = "lexical"
    if ranker:
        snippets: dict[str, str] = {}
        for name in ranked[:14]:
            try:
                snippets[name] = read_blob(root, base, name)[:2400]
            except (ValueError, UnicodeError):
                continue
        if snippets:
            try:
                preferred = ranker(objective, snippets)
                ranked = list(dict.fromkeys([*preferred, *ranked]))
                retrieval = "lexical+semantic"
            except (ValueError, OSError):
                retrieval = "lexical (semantic unavailable)"
    candidates = list(dict.fromkeys([*requested, *guidance, *ranked]))
    chunks: dict[str, dict[str, Any]] = {}
    remaining = 12_000
    for name in candidates[:24]:
        if name not in names or remaining < 200:
            continue
        try:
            source = read_blob(root, base, name)
        except (UnicodeError, ValueError):
            continue
        limit = 5000 if name in requested else 1600 if name in guidance else 2500
        body = excerpt(source, min(limit, remaining), terms)
        chunks[name] = {"text": body, "truncated": len(body) < len(source)}
        remaining -= len(body)
    return {"files": ranked[:75], "sources": chunks, "retrieval": retrieval}


def _find_line_sequence(
    haystack: list[str],
    needle: list[str],
    *,
    hint_index: int | None = None,
    ignore_trailing_ws: bool = False,
) -> list[int]:
    if not needle:
        return []
    n = len(needle)
    if n > len(haystack):
        return []

    def norm(line: str) -> str:
        return line.rstrip(" \t") if ignore_trailing_ws else line

    norm_needle = [norm(line) for line in needle]
    norm_haystack = [norm(line) for line in haystack]
    matches = [
        i
        for i in range(len(haystack) - n + 1)
        if norm_haystack[i : i + n] == norm_needle
    ]
    if len(matches) > 1 and hint_index is not None:
        # Disambiguate using the hunk header line hint when a single match lies near it.
        near = [m for m in matches if abs(m - hint_index) <= 25]
        if len(near) == 1:
            return near
    return matches


def apply_unified_diff(original: str, diff_text: str, *, filename: str = "<file>") -> str:
    """Apply a unified diff tolerantly without trusting LLM-calculated hunk line counts."""
    uses_crlf = "\r\n" in original
    norm_orig = original.replace("\r\n", "\n")
    had_trailing_nl = norm_orig.endswith("\n")
    orig_lines = norm_orig.splitlines()

    diff_lines = diff_text.replace("\r\n", "\n").splitlines()
    hunks: list[tuple[int | None, list[str], list[str]]] = []
    idx = 0
    while idx < len(diff_lines):
        line = diff_lines[idx]
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ", "new file mode", "old file mode")):
            idx += 1
            continue
        header = _HUNK_HEADER_RE.match(line)
        if header or line.strip().startswith("@@"):
            hint = max(0, int(header.group(1)) - 1) if header else None
            idx += 1
            old_block: list[str] = []
            new_block: list[str] = []
            while idx < len(diff_lines):
                body = diff_lines[idx]
                if body.startswith("@@") or body.startswith("diff --git "):
                    break
                if body.startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                if body.startswith("-"):
                    old_block.append(body[1:])
                elif body.startswith("+"):
                    new_block.append(body[1:])
                elif body.startswith(" "):
                    old_block.append(body[1:])
                    new_block.append(body[1:])
                elif body == "":
                    # Models sometimes omit the leading space on blank context lines.
                    old_block.append("")
                    new_block.append("")
                else:
                    raise ValueError(f"Malformed unified diff line in {filename}: {body[:60]!r}")
                idx += 1
            if old_block or new_block:
                hunks.append((hint, old_block, new_block))
        else:
            idx += 1

    if not hunks:
        raise ValueError(f"Unified diff contained no applicable hunks for {filename}")

    working = list(orig_lines)
    offset = 0
    for hint, old_block, new_block in hunks:
        if not old_block:
            # Pure insertion (e.g., empty file).
            pos = 0 if not working else (min(len(working), (hint or 0) + offset))
            working[pos:pos] = new_block
            offset += len(new_block)
            continue

        adjusted_hint = None if hint is None else max(0, hint + offset)
        matches = _find_line_sequence(working, old_block, hint_index=adjusted_hint)
        if not matches:
            matches = _find_line_sequence(
                working, old_block, hint_index=adjusted_hint, ignore_trailing_ws=True
            )
        if len(matches) != 1:
            reason = "no matching context" if not matches else f"ambiguous context ({len(matches)} matches)"
            raise ValueError(f"Unified diff hunk could not be applied to {filename}: {reason}")
        start = matches[0]
        working[start : start + len(old_block)] = new_block
        offset += len(new_block) - len(old_block)

    joined = "\n".join(working)
    if working and (had_trailing_nl or not original):
        joined += "\n"
    if uses_crlf:
        joined = joined.replace("\n", "\r\n")
    return joined


def _split_multi_file_diff(diff_text: str) -> list[dict[str, str]]:
    """Split a top-level unified diff string into per-file {path, diff} entries."""
    cleaned = diff_text.strip()
    if not cleaned:
        return []
    lines = cleaned.replace("\r\n", "\n").splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_path: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        if current_path and current_lines:
            sections.append((current_path, list(current_lines)))

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        m = _DIFF_GIT_RE.match(line)
        if m:
            flush()
            current_path = m.group(2)
            current_lines = [line]
            idx += 1
            continue
        if line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "):
            next_line = lines[idx + 1]
            target = next_line[4:].strip().split("\t", 1)[0]
            if target.startswith("b/"):
                target = target[2:]
            if current_path is None or (current_lines and not current_lines[0].startswith("diff --git ")):
                flush()
                current_path = target
                current_lines = [line, next_line]
                idx += 2
                continue
        if current_path is not None:
            current_lines.append(line)
        idx += 1
    flush()
    return [{"path": path, "diff": "\n".join(body) + "\n"} for path, body in sections if path != "/dev/null"]


def _apply_search_replace(current: str, anchor: str, replacement: str, name: str) -> str:
    uses_crlf = "\r\n" in current
    norm_current = current.replace("\r\n", "\n")
    norm_anchor = anchor.replace("\r\n", "\n")
    norm_replacement = replacement.replace("\r\n", "\n")

    if norm_current.count(norm_anchor) == 1:
        updated = norm_current.replace(norm_anchor, norm_replacement, 1)
    else:
        # Trailing-whitespace tolerant fallback if and only if unambiguous.
        cur_lines = norm_current.splitlines()
        anc_lines = norm_anchor.splitlines()
        rep_lines = norm_replacement.splitlines()
        matches = (
            _find_line_sequence(cur_lines, anc_lines, ignore_trailing_ws=True)
            if len(anc_lines) >= 1 and norm_anchor.strip()
            else []
        )
        if len(matches) != 1:
            raise ValueError(f"Edit anchor must match one exact source passage: {name}")
        start = matches[0]
        cur_lines[start : start + len(anc_lines)] = rep_lines
        updated = "\n".join(cur_lines) + ("\n" if norm_current.endswith("\n") else "")

    if uses_crlf:
        updated = updated.replace("\n", "\r\n")
    return updated


def _validate_target_path(
    name: Any,
    folded: set[str],
    names: Mapping[str, str],
    *,
    allow_tests: bool,
) -> str:
    if not isinstance(name, str) or not safe_name(name):
        raise ValueError("File path is outside the supported source scope")
    key = PurePosixPath(name).name.lower()
    lowered = name.casefold()
    if any(
        parent.as_posix().casefold() in folded
        for parent in PurePosixPath(name).parents
        if parent.as_posix() != "."
    ) or any(item.startswith(lowered + "/") for item in folded):
        raise ValueError(f"Replacement conflicts with a tracked path: {name}")
    is_test = (
        "tests" in PurePosixPath(name).parts
        or key.startswith("test_")
        or ".test." in key
        or ".spec." in key
    )
    if key in PROTECTED or (is_test and not allow_tests):
        raise ValueError(f"Protected check or dependency configuration: {name}")
    if name not in names and lowered in folded:
        raise ValueError(f"Invalid or duplicate replacement: {name}")
    return name


def changes(
    root: str | Path,
    base: str,
    names: Mapping[str, str],
    response: Mapping[str, Any],
    sources: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    allow_tests: bool = False,
) -> dict[str, str]:
    raw_rows = response.get("changes")
    rows: list[Any]
    if raw_rows is None:
        top_diff = response.get("diff") or response.get("patch")
        if isinstance(top_diff, str) and top_diff.strip():
            rows = _split_multi_file_diff(top_diff)
            if not rows:
                raise ValueError("Unified diff could not be parsed into file edits")
        else:
            rows = []
    elif isinstance(raw_rows, list):
        rows = list(raw_rows)
    else:
        raise ValueError("Expected at most eight file replacements")

    if len(rows) > 24:
        raise ValueError("Expected at most eight file replacements")

    existing = tree(root, base)
    folded = {name.casefold() for name in existing}
    originals: dict[str, str | None] = {}
    buffers: dict[str, str] = {}
    touched_full: set[str] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a file replacement object")
        name = _validate_target_path(row.get("path"), folded, names, allow_tests=allow_tests)
        if name not in originals:
            if len(originals) >= 8:
                raise ValueError("Expected at most eight file replacements")
            originals[name] = read_blob(root, base, name) if name in names else None

        old_orig = originals[name]
        current = buffers.get(name, old_orig)
        content = row.get("content")
        has_anchor = "old" in row or "new" in row
        has_hunks = "edits" in row
        has_diff = "diff" in row

        mode_count = sum(
            [content is not None, has_anchor, has_hunks, has_diff]
        )
        if mode_count != 1:
            raise ValueError(
                f"Specify exactly one edit format (content, old/new, edits, or diff) for {name}"
            )

        if has_anchor:
            anchor, replacement = row.get("old"), row.get("new")
            if (
                current is None
                or not isinstance(anchor, str)
                or not anchor
                or not isinstance(replacement, str)
            ):
                raise ValueError(f"Edit anchor must match one exact source passage: {name}")
            updated = _apply_search_replace(current, anchor, replacement, name)
        elif has_hunks:
            hunk_list = row.get("edits")
            if current is None or not isinstance(hunk_list, list) or not hunk_list or len(hunk_list) > 16:
                raise ValueError(f"Provide 1 to 16 old/new edits for {name}")
            updated = current
            for hunk in hunk_list:
                if not isinstance(hunk, dict):
                    raise ValueError(f"Invalid edit hunk object for {name}")
                anchor, replacement = hunk.get("old"), hunk.get("new")
                if not isinstance(anchor, str) or not anchor or not isinstance(replacement, str):
                    raise ValueError(f"Edit anchor must match one exact source passage: {name}")
                updated = _apply_search_replace(updated, anchor, replacement, name)
        elif has_diff:
            diff_text = row.get("diff")
            if not isinstance(diff_text, str) or not diff_text.strip():
                raise ValueError(f"Unified diff must be a non-empty string: {name}")
            updated = apply_unified_diff(current or "", diff_text, filename=name)
        else:
            if name in touched_full or name in buffers:
                raise ValueError(f"Invalid or duplicate replacement: {name}")
            if (
                old_orig is not None
                and sources is not None
                and (name not in sources or sources[name].get("truncated"))
            ):
                raise ValueError(f"Use a unique old/new passage or focus the complete file: {name}")
            if not isinstance(content, str):
                raise ValueError(f"Invalid or oversized replacement: {name}")
            updated = content
            if old_orig is not None and "\r\n" in old_orig and "\r\n" not in updated:
                updated = updated.replace("\n", "\r\n")
            touched_full.add(name)

        if not isinstance(updated, str) or "\0" in updated or len(updated.encode("utf-8")) > MAX_FILE:
            raise ValueError(f"Invalid or oversized replacement: {name}")
        buffers[name] = updated
        folded.add(name.casefold())

    edits: dict[str, str] = {}
    for name, updated in buffers.items():
        if updated != originals[name]:
            key = PurePosixPath(name).name.lower()
            if key.endswith(".py"):
                compile(updated, name, "exec")
            if key.endswith(".json"):
                json.loads(updated)
            edits[name] = updated
    return edits


def attach_history(root: str | Path, base: str, directory: Path) -> None:
    # Borrow immutable objects. Keep refs, config, index and new objects local.
    object_format = git(root, "rev-parse", "--show-object-format").decode().strip()
    git(directory, "init", "-q", f"--object-format={object_format}")
    objects = git(root, "rev-parse", "--path-format=absolute", "--git-path", "objects").rstrip(b"\r\n")
    if not objects or b"\n" in objects or b"\r" in objects:
        raise ValueError("Git object paths with line breaks cannot be used for a portable patch")
    alternate = directory / ".git" / "objects" / "info" / "alternates"
    # Git reads one LF-terminated path per line, even with Git for Windows.
    alternate.write_bytes(objects + b"\n")
    git(directory, "update-ref", "--no-deref", "HEAD", base)
    git(directory, "read-tree", base)


def validate_patch(root: str | Path, base: str, patch: bytes, scratch_parent: Path) -> None:
    """Validate that a patch applies cleanly against an isolated base index using git apply --check."""
    if not patch.strip():
        raise ValueError("Generated patch is empty")
    verify_dir = scratch_parent / ".verify-apply"
    verify_dir.mkdir(exist_ok=True)
    attach_history(root, base, verify_dir)
    try:
        git_with_input(verify_dir, patch, "apply", "--cached", "--check", "-")
    except ValueError as exc:
        raise ValueError(f"Patch failed git apply --check: {exc}") from exc


def stage(root: str | Path, base: str, edits: Mapping[str, str], directory: Path) -> bytes:
    attach_history(root, base, directory)
    for name, content in edits.items():
        target = directory / name
        # The directory starts empty except for its own Git metadata.
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
        file_mode = git(directory, "ls-files", "-s", "--", name).split(b" ", 1)[0]
        mode = file_mode.decode() if file_mode in (b"100644", b"100755") else "100644"
        blob = git(directory, "hash-object", "-w", "--no-filters", str(target)).decode().strip()
        git(directory, "update-index", "--add", "--cacheinfo", mode, blob, name)
    patch = git(directory, "diff", "--cached", "--binary", "--no-ext-diff", "--no-textconv", base, "--")
    validate_patch(root, base, patch, directory)
    return patch


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
