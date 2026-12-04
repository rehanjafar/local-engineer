import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess

MAX_FILE = 48_000
EXTENSIONS = set(".py .js .mjs .cjs .jsx .ts .mts .cts .tsx .css .scss .html .json .md .toml .go .rs .rkt .sql .txt .java .kt .vue .svelte".split())
PROTECTED = {"package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
             "pyproject.toml", "uv.lock", "tsconfig.json", "cargo.toml", "cargo.lock"}


def git(root, *args):
    result = subprocess.run(
        ["git", "--no-pager", "-c", "core.hooksPath=" + os.devnull, "-C", str(root), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45,
        env={**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
             "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"},
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Git command failed")
    return result.stdout


def revision(root):
    return git(root, "rev-parse", "--verify", "HEAD").decode().strip()


def safe_name(name):
    p = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (p.as_posix() != name or p.is_absolute() or windows.drive or "\\" in name
            or any(part.startswith(".") or part.rstrip(" .") != part
                   or re.search(r'[<>:"|?*\x00-\x1f]', part)
                   or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part)
                   for part in p.parts)):
        return False
    forbidden = ("secret", "credential", "private_key", "id_rsa", "id_ed25519")
    return p.suffix.lower() in EXTENSIONS and not any(x in name.lower() for x in forbidden)


def tree(root, base):
    result = {}
    entries = git(root, "ls-tree", "-rz", "--full-tree", base).split(b"\0")
    for entry in entries:
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        mode, kind, _ = meta.split()
        name = raw_name.decode(errors="surrogateescape")
        result[name] = mode.decode()
    return result


def snapshot(root, base):
    return {name: mode for name, mode in tree(root, base).items()
            if mode in {"100644", "100755"} and safe_name(name)}


def read_blob(root, base, name):
    spec = f"{base}:{name}"
    if int(git(root, "cat-file", "-s", spec)) > MAX_FILE:
        raise ValueError(f"File exceeds size limit: {name}")
    return git(root, "cat-file", "blob", spec).decode()


def excerpt(source, limit, terms):
    if len(source) <= limit:
        return source
    lines = source.splitlines()
    prefix_limit = int(limit * 0.55)
    prefix = source[:prefix_limit]
    first_unshown = prefix.count("\n") + 2
    # Prefer call sites and definitions after the top of a long file.
    def relevance(line):
        lower = line.casefold()
        count = sum(term in lower or (len(term) > 4 and term.endswith("s")
                                      and term[:-1] in lower) for term in terms)
        code = "(" in line or "import " in line or "export " in line
        return (count, code)
    candidates = sorted(range(first_unshown - 1, len(lines)),
                        key=lambda index: relevance(lines[index]), reverse=True)
    selected = set()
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


def context(root, base, names, objective, requested=(), guidance=(), ranker=None):
    terms = set(re.findall(r"[a-z][a-z0-9_]{2,}", objective.lower()))
    terms -= {"the", "and", "for", "with", "this", "from", "that"}
    def score(name):
        parts = set(re.findall(r"[a-z][a-z0-9_]{2,}", name.lower()))
        return (-len(terms & parts), -int(Path(name).name.lower().startswith("readme")), name)
    matched = set()
    terms_to_search = sorted(terms, key=lambda item: (-len(item), item))[:8]
    if terms_to_search:
        try:
            matches = git(root, "grep", "-l", "-z", "-i", "-F",
                          *[arg for term in terms_to_search for arg in ("-e", term)], base, "--")
            matched = {item.decode(errors="replace").partition(":")[2] for item in matches.split(b"\0")}
        except ValueError:
            pass
    ranked = sorted(names, key=lambda name: (score(name)[0], name not in matched, *score(name)[1:]))
    retrieval = "lexical"
    if ranker:
        snippets = {}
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
    chunks = {}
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


def changes(root, base, names, response, sources=None):
    rows = response.get("changes", [])
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError("Expected at most eight file replacements")
    edits = {}
    existing = tree(root, base)
    folded = {name.casefold() for name in existing}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a file replacement object")
        name, content = row.get("path"), row.get("content")
        if not isinstance(name, str) or not safe_name(name):
            raise ValueError("File path is outside the supported source scope")
        key = PurePosixPath(name).name.lower()
        lowered = name.casefold()
        if any(parent.as_posix().casefold() in folded for parent in PurePosixPath(name).parents
               if parent.as_posix() != ".") or any(item.startswith(lowered + "/") for item in folded):
            raise ValueError(f"Replacement conflicts with a tracked path: {name}")
        if key in PROTECTED or "tests" in PurePosixPath(name).parts or key.startswith("test_") or ".test." in key or ".spec." in key:
            raise ValueError(f"Protected check or dependency configuration: {name}")
        if (name in edits or (name not in names and lowered in folded)):
            raise ValueError(f"Invalid or duplicate replacement: {name}")
        old = read_blob(root, base, name) if name in names else None
        if "old" in row or "new" in row:
            anchor, replacement = row.get("old"), row.get("new")
            if (content is not None or old is None or not isinstance(anchor, str)
                    or not anchor or not isinstance(replacement, str) or old.count(anchor) != 1):
                raise ValueError(f"Edit anchor must match one exact source passage: {name}")
            content = old.replace(anchor, replacement, 1)
        elif old is not None and sources is not None and (
                name not in sources or sources[name]["truncated"]):
            raise ValueError(f"Use a unique old/new passage or focus the complete file: {name}")
        if not isinstance(content, str) or "\0" in content or len(content.encode()) > MAX_FILE:
            raise ValueError(f"Invalid or oversized replacement: {name}")
        folded.add(name.casefold())
        if content != old:
            if key.endswith(".py"):
                compile(content, name, "exec")
            if key.endswith(".json"):
                json.loads(content)
            edits[name] = content
    return edits


def attach_history(root, base, directory):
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


def stage(root, base, edits, directory):
    attach_history(root, base, directory)
    for name, content in edits.items():
        target = directory / name
        # The directory starts empty except for its own Git metadata.
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode())
        file_mode = git(directory, "ls-files", "-s", "--", name).split(b" ", 1)[0]
        mode = file_mode.decode() if file_mode in (b"100644", b"100755") else "100644"
        blob = git(directory, "hash-object", "-w", "--no-filters", str(target)).decode().strip()
        git(directory, "update-index", "--add", "--cacheinfo", mode, blob, name)
    patch = git(directory, "diff", "--cached", "--binary", "--no-ext-diff", "--no-textconv", base, "--")
    git(directory, "diff", "--cached", "--check", base, "--")
    return patch


def digest(data):
    return hashlib.sha256(data).hexdigest()
