from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engineer import assistant, memory


class ChatMemoryTests(unittest.TestCase):
    def test_model_changes_keep_memory_and_sync_folder_shares_it(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            shared = root / "synced"
            shared.mkdir()
            with patch.object(memory, "home", return_value=root / "mac"):
                with patch.object(assistant, "answer", return_value="First answer"):
                    assistant.converse("First question", model="one", excerpt="do not persist")
                directory = memory.configure(shared)
                self.assertNotIn("do not persist", next(directory.glob("*.json")).read_text())
            with patch.object(memory, "home", return_value=root / "samsung"):
                memory.configure(shared)
                with patch.object(assistant, "answer", return_value="Second answer") as answer:
                    assistant.converse("Second question", model="two")
                    self.assertEqual(answer.call_args.kwargs["history"][0]["answer"], "First answer")
                memory.clear()
                # A turn started earlier can arrive after a clear from a different device.
                memory.save(directory, 1, "old question", "old answer")
            with patch.object(memory, "home", return_value=root / "mac"):
                self.assertEqual(memory.snapshot(), [])
