"""Tests for deterministic run manifests, tamper detection, and check/inference replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from engineer import checks, manifest, models, portable, repo, worker
from engineer.store import Store


def _make_sample_repo(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    repo.git(path, "init", "-q")
    repo.git(path, "config", "core.autocrlf", "false")
    (path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (path / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\n"
        "class T(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )
    repo.git(path, "add", ".")
    repo.git(
        path,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "Initial buggy version",
    )
    return repo.revision(path)


class TestManifestAndReplay(unittest.TestCase):
    def test_run_emits_manifest_and_check_replay_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            base = _make_sample_repo(project)
            store = Store(tmp_path / "state")
            contracts = [[sys.executable, "-m", "unittest", "-v"]]
            store.register("demo", project, contracts, checks.LOCAL_BACKEND)
            task_id = store.enqueue("demo", base, "Fix add", "edit", "qwen3.5:9b", 0, None, ["calc.py"])

            def generator(model: str, system: str, payload: dict[str, Any]) -> models.GenerationResult:
                return models.GenerationResult(
                    data={
                        "summary": "Replace subtraction with addition",
                        "changes": [{"path": "calc.py", "old": "return a - b", "new": "return a + b"}],
                    },
                    model=model,
                    prompt_eval_count=200,
                    eval_count=40,
                    eval_duration_ns=1_000_000_000,
                    total_duration_ns=1_500_000_000,
                )

            result = worker.run(
                store,
                task_id,
                loader=lambda: {"qwen3.5:9b": {"digest": "sha256:deadbeef"}},
                generator=generator,
                temperature=0.0,
                seed=7,
            )
            assert result is not None
            self.assertEqual(result["status"], "verified")
            self.assertTrue(result["manifest"].endswith(".manifest.json"))

            mpath = store.home / "manifests" / result["manifest"]
            loaded = manifest.load_manifest(mpath, expected_sha256=result["manifest_sha256"])
            self.assertEqual(loaded["schema_version"], manifest.MANIFEST_SCHEMA_VERSION)
            self.assertEqual(loaded["base_commit"], base)
            self.assertEqual(loaded["model"]["tag"], "qwen3.5:9b")
            self.assertEqual(loaded["model"]["digest"], "sha256:deadbeef")
            self.assertEqual(loaded["inference"]["temperature"], 0.0)
            self.assertEqual(loaded["inference"]["seed"], 7)
            self.assertTrue(loaded["prompt"]["system_sha256"])
            self.assertTrue(loaded["prompt"]["payload_sha256"])
            self.assertEqual(loaded["outcome"]["patch_sha256"], result["sha256"])
            self.assertEqual(loaded["outcome"]["checks"]["baseline_exits"], [1])
            self.assertEqual(loaded["outcome"]["checks"]["candidate_exits"], [0])
            self.assertEqual(loaded["outcome"]["telemetry"]["tokens_per_sec"], 40.0)
            self.assertIn("trajectory", loaded)
            self.assertEqual(len(loaded["trajectory"]["attempts"]), 1)

            # Ensure v1 manifests remain backward-compatible with load_manifest.
            v1_path = tmp_path / "legacy.manifest.json"
            v1_copy = {**loaded, "schema_version": 1}
            v1_copy.pop("trajectory", None)
            v1_path.write_text(json.dumps(v1_copy), encoding="utf-8")
            self.assertEqual(manifest.load_manifest(v1_path)["schema_version"], 1)

            (project / "calc.py").write_text("# dirty working tree\n", encoding="utf-8")
            replay = manifest.replay_checks(
                loaded,
                project,
                contracts=contracts,
                backend=checks.LOCAL_BACKEND,
            )
            self.assertTrue(replay["deterministic_match"])
            self.assertTrue(replay["patch_apply_ok"])
            self.assertTrue(replay["patch_sha_match"])
            self.assertEqual(replay["replayed_candidate_exits"], [0])
            self.assertEqual((project / "calc.py").read_text(encoding="utf-8"), "# dirty working tree\n")

            mpath.write_text(mpath.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Manifest checksum mismatch"):
                manifest.load_manifest(mpath, expected_sha256=result["manifest_sha256"])

    def test_inference_replay_detects_exact_match_and_model_digest_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            base = _make_sample_repo(project)
            store = Store(tmp_path / "state")
            contracts = [[sys.executable, "-m", "unittest", "-v"]]
            store.register("demo", project, contracts, checks.LOCAL_BACKEND)
            task_id = store.enqueue("demo", base, "Fix add", "edit", "qwen3.5:9b", 0, None, ["calc.py"])

            def generator(model: str, system: str, payload: dict[str, Any]) -> dict[str, Any]:
                return {
                    "summary": "Fix add",
                    "changes": [{"path": "calc.py", "old": "return a - b", "new": "return a + b"}],
                }

            result = worker.run(
                store,
                task_id,
                loader=lambda: {"qwen3.5:9b": {"digest": "sha256:v1"}},
                generator=generator,
            )
            assert result is not None
            loaded = manifest.load_manifest(store.home / "manifests" / result["manifest"])

            same = manifest.replay_inference(
                loaded,
                project,
                contracts=contracts,
                backend=checks.LOCAL_BACKEND,
                loader=lambda: {"qwen3.5:9b": {"digest": "sha256:v1"}},
                generator=generator,
            )
            self.assertTrue(same["patch_exact_match"])
            self.assertTrue(same["model_digest_match"])
            self.assertEqual(same["warnings"], [])

            drifted = manifest.replay_inference(
                loaded,
                project,
                contracts=contracts,
                backend=checks.LOCAL_BACKEND,
                loader=lambda: {"qwen3.5:9b": {"digest": "sha256:v2"}},
                generator=generator,
            )
            self.assertFalse(drifted["model_digest_match"])
            self.assertTrue(any("Model digest drifted" in w for w in drifted["warnings"]))

    def test_checkpoint_preserves_manifests_and_cli_replay_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "repo"
            base = _make_sample_repo(project)
            state = tmp_path / "state"
            store = Store(state)
            contracts = [[sys.executable, "-m", "unittest", "-v"]]
            store.register("demo", project, contracts, checks.LOCAL_BACKEND)
            task_id = store.enqueue("demo", base, "Fix add", "edit", "mock:1b", 0, None, ["calc.py"])

            result = worker.run(
                store,
                task_id,
                loader=lambda: {"mock:1b": {"digest": "sha256:aaa"}},
                generator=lambda *_: {
                    "summary": "Fix add",
                    "changes": [{"path": "calc.py", "old": "return a - b", "new": "return a + b"}],
                },
            )
            assert result is not None

            env = {**os.environ, "ENGINEER_HOME": str(state), "ENGINEER_SEMANTIC": "0"}
            repo_root = Path(__file__).resolve().parents[1]
            show = subprocess.run(
                [sys.executable, "-B", "-m", "engineer", "manifest", task_id],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            )
            self.assertEqual(json.loads(show.stdout)["task_id"], task_id)

            replayed = subprocess.run(
                [sys.executable, "-B", "-m", "engineer", "replay", task_id, "--mode", "checks"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            )
            self.assertTrue(json.loads(replayed.stdout)["deterministic_match"])

            archive = portable.export(store, tmp_path / "handoff.zip")
            restored_dir = portable.restore(archive, tmp_path / "restored")
            self.assertTrue((restored_dir / "manifests" / result["manifest"]).is_file())


if __name__ == "__main__":
    unittest.main()
