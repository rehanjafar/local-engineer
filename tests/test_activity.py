from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engineer import activity
from engineer.store import Store


class MiniActivityTests(unittest.TestCase):
    def test_running_task_phase_and_recent_status_drive_pose(self):
        with TemporaryDirectory() as temp, patch.object(activity, "home", return_value=Path(temp)):
            self.assertEqual(activity.current(), "idle")
            db = Store(Path(temp))
            db.register("demo", temp, [], None)
            job = db.enqueue("demo", "a" * 40, "Update app", "edit", None, 0, None)
            task = db.claim(job)
            self.assertEqual(activity.current(), "coding")
            db.record_progress(task, {"phase": "checking"})
            self.assertEqual(activity.current(), "checking")
            db.finish(task, "verified", {})
            self.assertEqual(activity.current(), "done")
            with patch.object(activity.time, "time", return_value=db.tasks(job)[0]["updated"] + 13):
                self.assertEqual(activity.current(), "idle")
