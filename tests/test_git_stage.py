"""Patch generation must not inherit line endings or Git configuration from the host."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from engineer import repo


class GitObjectStorageTests(unittest.TestCase):
    def test_patch_with_space_and_unicode_in_git_directory(self):
        for object_format in ("sha1", "sha256"):
            with self.subTest(object_format=object_format), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                source = base / "example équipe"
                source.mkdir()
                repo.git(source, "init", "-q", f"--object-format={object_format}")
                repo.git(source, "config", "core.autocrlf", "false")
                source_file = source / "answer.py"
                source_file.write_bytes(b"answer = 41\n")
                repo.git(source, "add", "answer.py")
                repo.git(source, "-c", "user.name=Test", "-c", "user.email=fixture@example.invalid",
                         "-c", "commit.gpgsign=false", "commit", "-qm", "Start fixture")
                revision = repo.revision(source)
                snapshot = base / "patch-stage"
                snapshot.mkdir()
                diff = repo.stage(source, revision, {"answer.py": "answer = 42\n"}, snapshot)
                alternate = snapshot / ".git" / "objects" / "info" / "alternates"
                self.assertTrue(alternate.read_bytes().endswith(b"objects\n"))
                self.assertNotIn(b"\r", alternate.read_bytes())
                self.assertIn(b"+answer = 42\n", diff)
                subprocess.run(["git", "-C", str(source), "apply", "--check", "-"],
                               input=diff, check=True, capture_output=True)
                self.assertEqual(source_file.read_bytes(), b"answer = 41\n")
                self.assertEqual(repo.git(source, "status", "--porcelain"), b"")


if __name__ == "__main__":
    unittest.main()
