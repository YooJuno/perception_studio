"""Mapping publishes only results from complete pinned LiDAR research runs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import lidar_research_workflow as workflow


class LiDARResearchWorkflowTests(unittest.TestCase):
    def mock_recording(self, root):
        method = "kiss-matcher"
        directory = root / "cache" / method
        directory.mkdir(parents=True)
        (directory / "SOURCE.json").write_text(json.dumps({
            "schema_version": 1, "complete": True, "method": method, "artifacts": workflow.wheel_sources(method),
        }))
        recording = root / "frames.jsonl"
        recording.touch()
        return recording

    def test_modified_wheel_is_rejected_before_starting_registration(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording = self.mock_recording(root)
            wheel = root / "cache/kiss-matcher" / workflow.KISS_WHEEL
            with wheel.open("wb") as stream:
                stream.truncate(workflow.WHEELS[workflow.KISS_WHEEL][2])
            with patch.object(workflow, "verify_platform"), patch.object(workflow, "run_process") as process:
                with self.assertRaisesRegex(ValueError, "published SHA-256"):
                    workflow.run("kiss-matcher", root / "cache", recording, "scene", "a", "b", root / "result")
                process.assert_not_called()
            self.assertFalse((root / "result").exists())

    def test_failed_or_cancelled_work_does_not_publish_staged_outputs(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel), TemporaryDirectory() as temporary:
                root = Path(temporary)
                recording = self.mock_recording(root)

                def process(command, **_):
                    report = command[-1]
                    report.parent.mkdir()
                    report.write_text('{"type":"WrongType","schema_version":1,"dataset_only":true}')
                    if cancel:
                        raise KeyboardInterrupt
                    return "upstream finished"

                with patch.object(workflow, "verify_platform"), patch.object(workflow, "verify_wheels"), \
                        patch.object(workflow, "run_process", side_effect=process):
                    with self.assertRaises(KeyboardInterrupt if cancel else ValueError):
                        workflow.run("kiss-matcher", root / "cache", recording, "scene", "a", "b", root / "result")
                self.assertFalse((root / "result").exists())
                self.assertFalse(list(root.glob(".lidar-research-*")))


if __name__ == "__main__":
    unittest.main()
