"""Exercise Local Engineer against a real local Ollama model in a disposable checkout."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "def total(a, b):\n    return a - b\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="An already installed Ollama model tag")
    args = parser.parse_args()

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
        source = repo / "maths.py"
        source.write_text(ORIGINAL, encoding="utf-8")
        git("add", "maths.py")
        git("-c", "user.name=Local Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Add sample arithmetic")
        cli("register", "fixture", str(repo))
        task = cli("queue", "fixture",
                   "In maths.py, correct total to add its arguments rather than subtract. Change only the return expression.",
                   "--model", args.model, "--focus", "maths.py")["id"]
        result = cli("run", task)
        if result.get("status") != "review" or git("status", "--porcelain"):
            raise RuntimeError("Expected an unapplied patch and a clean sample checkout")
        patch = cli("review", task)[0].get("patch_path")
        if not patch:
            raise RuntimeError("Review did not contain a patch")
        git("apply", "--check", patch)
        git("apply", patch)
        if source.read_text(encoding="utf-8") != ORIGINAL.replace("a - b", "a + b"):
            raise RuntimeError("Candidate was not the requested one-line fix")
        print(f"{smoke['model']}: model smoke and reviewable arithmetic patch passed")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Live smoke failed: {error}")
