import unittest
from unittest.mock import patch

from engineer import assistant


class AssistantTests(unittest.TestCase):
    def test_basic_help_works_without_ollama(self):
        with patch.object(assistant.models, "installed", side_effect=AssertionError):
            self.assertIn("--drain", assistant.answer("What does queue mean?"))

    def test_window_reads_clipboard_only_when_selected(self):
        dialogs = ["Ask\nWhat is this?", "Ask Again", "Ask with Clipboard\nExplain this", "Close"]
        with patch.object(assistant, "ensure_mac"), \
             patch.object(assistant, "dialog", side_effect=dialogs), \
             patch.object(assistant, "selection", return_value="copied text") as selection, \
             patch.object(assistant, "converse", return_value="A reply") as answer:
            assistant.window()
        selection.assert_called_once()
        self.assertIsNone(answer.call_args_list[0].kwargs["excerpt"])
        self.assertEqual(answer.call_args_list[1].kwargs["excerpt"], "copied text")

    def test_strips_control_codes_from_model_reply(self):
        with patch.object(assistant.models, "installed", return_value={"qwen3.5:9b": {}}), \
             patch.object(assistant.models, "generate", return_value={"answer": "Hello\x1b[33m"}):
            self.assertNotIn("\x1b", assistant.answer("How do I register Iris?", guide="guide"))
