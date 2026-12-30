import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.recording_progress import report_progress, report_transfer


class RecordingProgressTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "progress.json"
        target = patch.dict(os.environ, MOBIUS_RECORDING_PROGRESS=str(self.path))
        target.start()
        self.addCleanup(target.stop)

    def snapshot(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_transfer_limit_is_not_a_known_size(self):
        report_transfer({"bytes_done": 4567, "max_bytes": 500_000_000})
        self.assertEqual(self.snapshot(), dict(stage="Downloading", done=4567, total=0,
                                               unit="bytes", received=0))

    def test_final_count_and_next_stage_are_not_throttled(self):
        report_transfer(dict(bytes_done=100, files_done=1, files_total=3))
        report_transfer(dict(bytes_done=310, files_done=3, files_total=3))
        self.assertEqual(self.snapshot(), dict(stage="Downloading", done=3, total=3,
                                               unit="files", received=310))
        report_progress("Indexing recording")
        self.assertEqual(self.snapshot()["stage"], "Indexing recording")
        self.assertEqual(self.snapshot()["total"], 0)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_unavailable_ui_does_not_fail_import(self):
        with patch.dict(os.environ, MOBIUS_RECORDING_PROGRESS=str(self.path / "missing")):
            report_progress("Indexing images")
        self.assertFalse(self.path.exists())
