"""Exercise Local Engineer against a real local Ollama model in a disposable checkout."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {
    "python": (
        "maths.py", "def total(a, b):\n    return a - b\n", "a - b", "a + b",
        "In maths.py, correct total to add its arguments rather than subtract. Change only the return expression.",
        (sys.executable, "-B", "-c", "from maths import total; assert total(3,4)==7; assert total(-5,2)==-3"),
    ),
    "javascript": (
        "pages.mjs",
        "/** Return the number of pages needed to display all results. */\n"
        "export function pageCount(total, pageSize) {\n  return Math.floor(total / pageSize);\n}\n",
        "Math.floor", "Math.ceil",
        "Fix pageCount in pages.mjs so the partial final page is counted. Use Math.ceil for the division and change nothing else.",
        ("node", "--input-type=module", "-e",
         'import assert from "node:assert/strict"; import {pageCount} from "./pages.mjs";'
         'assert.equal(pageCount(21,10),3); assert.equal(pageCount(20,10),2); assert.equal(pageCount(0,10),0);'),
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="An already installed Ollama model tag")
    parser.add_argument("--fixture", choices=FIXTURES, default="python", help="Language for the disposable sample")
    args = parser.parse_args()
    name, original, wrong, correct, objective, test = FIXTURES[args.fixture]

    with tempfile.TemporaryDirectory(prefix="engineer-live-smoke-") as temp:
        workspace = Path(temp)
        repo = workspace / "sample"
        repo.mkdir()
        env = {
            **os.environ,
            "ENGINEER_HOME": str(workspace / "state"),
            "ENGINEER_SEMANTIC": "0",
        }

        def cli(*commands):
            result = subprocess.run(
                [sys.executable, "-B", "-m", "engineer", *commands],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=200,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip())
            return json.loads(result.stdout)

        def git(*commands):
            return subprocess.check_output(["git", "-C", str(repo), *commands], text=True)

        smoke = cli("model-smoke", args.model)[0]
        if smoke.get("status") != "passed":
            raise RuntimeError(smoke.get("error", "Model smoke did not pass"))
        git("init", "-q")
        git("config", "core.autocrlf", "false")
        source = repo / name
        source.write_bytes(original.encode())
        git("add", name)
        git("-c", "user.name=Local Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Add sample code")
        cli("register", "fixture", str(repo))
        task = cli("queue", "fixture", objective, "--model", args.model, "--focus", name)["id"]
        result = cli("run", task)
        if result.get("status") != "review" or git("status", "--porcelain"):
            raise RuntimeError("Expected an unapplied patch and a clean sample checkout")
        patch = cli("review", task)[0].get("patch_path")
        if not patch:
            raise RuntimeError("Review did not contain a patch")
        git("apply", "--check", patch)
        git("apply", patch)
        if source.read_bytes() != original.replace(wrong, correct).encode():
            raise RuntimeError("Candidate was not the requested one-line fix")
        subprocess.run(test, cwd=repo, check=True, timeout=20)
        print(f"{smoke['model']}: model smoke, reviewable patch and {args.fixture} behavior checks passed")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Live smoke failed: {error}")
