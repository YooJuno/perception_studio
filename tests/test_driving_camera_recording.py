import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from tools.driving_camera_recording import camera_frames, prepare_camera


class CameraRecordingTest(unittest.TestCase):
    def test_camera_folder_roundtrip_uses_original_files_and_no_synthetic_clock(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "camera"
            images.mkdir()
            for name in ("10.png", "2.png"):
                self.assertTrue(cv2.imwrite(str(images / name), np.zeros((48, 64, 3), np.uint8)))
            manifest = prepare_camera(root, "camera-local", images)
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            self.assertEqual([row["cameras"][0]["image"] for row in rows],
                             [str(images.resolve() / name) for name in ("2.png", "10.png")])
            for row in rows:
                self.assertNotIn("timestamp_ns", row)
                self.assertNotIn("lidar", row)
                self.assertNotIn("world_from_ego", row)
            self.assertEqual(prepare_camera(root, "camera-local", images), manifest)

    def test_stereo_keeps_both_exposures_and_groups_at_latest_capture(self):
        source = SimpleNamespace(count=1, paths=["l.png"], right_paths=["r.png"], timestamps_recorded=True,
                                 timestamps_ns=[102], right_timestamps_ns=[104])
        row, = camera_frames(source, "camera-local", "pair")
        self.assertEqual(row["timestamp_ns"], 104)
        self.assertEqual([(c["camera_id"], c["timestamp_ns"]) for c in row["cameras"]],
                         [("left", 102), ("right", 104)])
        source.timestamps_recorded = False
        untimed, = camera_frames(source, "camera-local", "pair")
        self.assertNotIn("timestamp_ns", untimed)
        self.assertTrue(all("timestamp_ns" not in camera for camera in untimed["cameras"]))

    def test_surround_group_without_clock_and_rgbd_without_lidar(self):
        rig = SimpleNamespace(count=1, groups=[(dict(front="front.jpg", rear="rear.jpg"), None)])
        row, = camera_frames(rig, "camera-local", "rig")
        self.assertEqual(len(row["cameras"]), 2)
        self.assertNotIn("timestamp_ns", row)
        rgbd = SimpleNamespace(count=1, reader=SimpleNamespace(paths=[("rgb.png", "depth.png")]),
                               timestamps_recorded=True, timestamp_ns=lambda i: 88)
        row, = camera_frames(rgbd, "camera-local", "depth")
        self.assertEqual(row["timestamp_ns"], 88)
        self.assertEqual([c["image"] for c in row["cameras"]], ["rgb.png"])
        self.assertNotIn("lidar", row)
