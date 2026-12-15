from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import occupancy_detected as detected
from tools.processing_queue import write_json


class DetectedTests(unittest.TestCase):
    def setUp(self):
        pose = np.eye(4)
        pose[:3, 3] = [2., 0., 0.]
        self.frame = dict(scene="s", frame="f", sample_token="t", timestamp_domain="nuscenes_unix",
                          timestamp_ns=100, world_from_lidar=pose.tolist())
        self.row = dict(frame="f", timestamp_ns=100, timestamp_domain="nuscenes_unix",
                        evidence="observed", class_name="car",
                        box_lidar=dict(center_m=[1, 2, 3], size_m=[4., 2., 1.5], orientation_xyzw=[0, 0, 0, 1]))
        self.track = dict(scene="s", track_id="1", observations=[self.row])

    def test_measured_pose_and_size_order_exclude_coasting(self):
        self.track["observations"].append(dict(self.row, evidence="predicted_gap"))
        boxes = detected.observed_boxes([self.track], [self.frame])["t"]
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0].translation, [3, 2, 3])
        np.testing.assert_allclose(boxes[0].rotation, [1, 0, 0, 0])
        self.assertEqual(boxes[0].size, (2., 4., 1.5))
        self.assertEqual(boxes[0].instance_token, ("s", "1", "car"))

    def test_rejects_scene_or_clock_mismatch(self):
        for change in (dict(timestamp_ns=101), dict(timestamp_domain="relative"), dict(scene="other")):
            with self.assertRaisesRegex(ValueError, "timestamp or scene"):
                detected.observed_boxes([self.track], [dict(self.frame, **change)])

    def test_latest_full_rate_run_with_same_detector_and_threshold_required(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for scene, version, sweeps, score in [("a", 1, True, .35), ("a", 2, True, .35),
                                                  ("a", 3, False, .35), ("b", 1, True, .5)]:
                run = root / scene / str(version) / "result"
                (run / "native").mkdir(parents=True)
                (run / "native/tracks.tsv").touch()
                (run / "scans.tsv").touch()
                write_json(run / "summary.json", dict(scene=scene, model="tiny", type="NuScenesSceneDetection",
                                                      release="v1.0-mini", sweeps=sweeps, score=score, version=1))
            self.assertEqual(detected.candidates(root, "a")[("tiny", .35)][0].parent.name, "2")
            with patch.object(detected, "checked_frames", return_value={}), self.assertRaisesRegex(ValueError, "same model"):
                detected.load(root, root, root, ("a", "b"))
