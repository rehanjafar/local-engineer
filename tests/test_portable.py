import os
from pathlib import Path
import stat
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zipfile

from engineer import memory, portable
from engineer.store import Store


class PortableTest(unittest.TestCase):
    def test_package_includes_mini_and_detects_changed_files(self):
        with TemporaryDirectory() as temp:
            drive = Path(temp)
            package = Path(portable.install_usb(drive, drive, min_free=0)["destination"])
            self.assertTrue((package / "mac/EngineerMini.swift").is_file())
            self.assertTrue((package / "install-mini.command").is_file())
            self.assertGreater(portable.verify_usb(package)["verified_files"], 10)
            (package / "start-windows.cmd").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed toolkit file"):
                portable.verify_usb(package)

    def test_windows_install_copies_an_independent_launcher_and_refuses_replacement(self):
        with TemporaryDirectory() as temp:
            install = Path(temp) / "toolkit with spaces"
            result = portable.install_windows(install)
            self.assertFalse(result["startup_worker_installed"])
            self.assertTrue(Path(result["launcher"]).is_file())
            self.assertTrue((install / "engineer/__main__.py").is_file())
            if os.name == "nt":
                args = ["cmd", "/d", "/c", "engineer.cmd", "--help"]
            else:
                args = [os.fspath(Path(os.sys.executable)), "-B", "-m", "engineer", "--help"]
            launched = subprocess.check_output(args, cwd=install, text=True, timeout=20)
            self.assertIn("install-windows", launched)
            with self.assertRaisesRegex(ValueError, "no Windows install was replaced"):
                portable.install_windows(install)

    @unittest.skipUnless(os.name == "posix", "POSIX permission bits")
    def test_checkpoint_file_and_restored_state_are_private(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            previous = os.umask(0o022)
            try:
                source = Store(root / "source")
                source.register("demo", root, [], None)
                source.note("demo", "local notes", "not public")
                checkpoint = portable.export(source, root / "handoff.zip")
                restored = portable.restore(checkpoint, root / "restored")
            finally:
                os.umask(previous)
            self.assertEqual(stat.S_IMODE(checkpoint.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(restored.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((restored / "patches").stat().st_mode), 0o700)
            self.assertEqual(Store(restored).notes("demo"), {"local notes": "not public"})

    @unittest.skipUnless(shutil.which("age") and shutil.which("age-keygen"), "age is unavailable")
    def test_encrypted_handoff_preserves_recent_history_and_rejects_tampering(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            identity = directory / "key.txt"
            subprocess.run(["age-keygen", "-o", str(identity)], check=True, capture_output=True)
            recipient = subprocess.check_output(["age-keygen", "-y", str(identity)], text=True).strip()
            store = Store(directory / "first")
            memory.save(store.home / "chat-v1", 1, "Old question", "Old answer")
            memory.atomic_json(store.home / "chat-v1" / ("2-" + "a" * 32 + ".json"),
                               {"kind": "clear", "time": 2})
            memory.save(store.home / "chat-v1", 3, "Recent question", "Recent answer")
            with self.assertRaisesRegex(ValueError, "age filename"):
                portable.export(store, directory / "plain.zip", include_history=True)
            checkpoint = portable.export(store, directory / "handoff.zip.age",
                                         recipient=recipient, include_history=True)
            self.assertFalse(zipfile.is_zipfile(checkpoint))
            restored = portable.restore(checkpoint, directory / "second", identity=identity)
            self.assertEqual(memory.snapshot(restored / "chat-v1"),
                             [{"question": "Recent question", "answer": "Recent answer"}])
            original = checkpoint.read_bytes()
            checkpoint.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "could not complete"):
                portable.restore(checkpoint, directory / "third", identity=identity)
            self.assertFalse((directory / "third").exists())
