import hashlib
import os
from pathlib import Path
import secrets
import signal
import shutil
import subprocess
from tempfile import TemporaryFile
import zipfile

from .repo import git
from . import macos


def execute(argv, seconds, *, cwd=None, env=None):
    with TemporaryFile() as output:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                   start_new_session=os.name == "posix")
        def stop():
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait()
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            stop()
            code = None
        except KeyboardInterrupt:
            stop()
            raise
        size = output.tell()
        output.seek(max(0, size - 8000))
        return {"exit": code, "output": output.read().decode(errors="replace")}


def prepare(root, base, target):
    target.mkdir()
    archive = git(root, "archive", "--format=zip", base)
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(archive)) as source:
        if sum(entry.file_size for entry in source.infolist()) > 200_000_000:
            raise ValueError("Repository snapshot exceeds verification size limit")
        seen = set()
        for entry in source.infolist():
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Verification snapshot contains a symbolic link")
            name = entry.filename.rstrip("/")
            rel = Path(name)
            if (not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in name
                    or ":" in name or name.casefold() in seen):
                raise ValueError("Unsafe or ambiguous repository path")
            seen.add(name.casefold())
            if entry.is_dir():
                (target / rel).mkdir(parents=True, exist_ok=True)
            else:
                path = target / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source.read(entry))
                if (entry.external_attr >> 16) & 0o100:
                    path.chmod(0o755)


def verify(root, base, edits, contracts, image, directory):
    if not contracts:
        return {"status": "unconfigured", "checks": []}
    if image == macos.BACKEND:
        return macos.verify(root, base, edits, contracts, directory, prepare, execute)
    if not image or not shutil.which("docker") or "," in str(directory):
        return {"status": "unavailable", "checks": [], "reason": "A local Docker image and Docker are required"}
    inspected = execute(["docker", "image", "inspect", "--format", "{{.Id}}", image], 12)
    image_id = inspected["output"].strip()
    if inspected["exit"] != 0 or not image_id.startswith("sha256:"):
        return {"status": "unavailable", "checks": [], "reason": "Configured Docker image is unavailable locally"}

    def run_phase(phase, replacements):
        target = directory / phase
        prepare(root, base, target)
        for name, content in replacements.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
        results = []
        for i, command in enumerate(contracts):
            container = "engineer-" + secrets.token_hex(8)
            argv = ["docker", "run", "--rm", "--name", container, "--pull=never",
                    "--network=none", "--read-only", "--cap-drop=ALL",
                    "--security-opt=no-new-privileges", "--pids-limit=128",
                    "--memory=2g", "--cpus=2", "--user=65534:65534",
                    "--log-driver=none", "--tmpfs", "/tmp:size=256m",
                    "--mount", f"type=bind,src={target},dst=/repo,readonly",
                    "-w", "/repo", "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
                    "--entrypoint", command[0], image_id, *command[1:]]
            try:
                result = execute(argv, 90)
            finally:
                execute(["docker", "rm", "-f", container], 8)
            results.append({"index": i, **result})
        return results

    baseline = run_phase("baseline", {})
    candidate = run_phase("candidate", edits)
    return {"status": "passed" if all(r["exit"] == 0 for r in candidate) else "failed",
            "image": image_id, "baseline": baseline, "checks": candidate}
