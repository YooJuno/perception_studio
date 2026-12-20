import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.fusion_recovery import recover, scan_points
from tools.fusion_replay import replay
from tools.fusion_scores import FEATURES


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        pose = np.eye(4)
        pose[2, 3] = 1.5
        camera = dict(camera_id="front", timestamp_ns=1, T_camera_source=[
            [0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
            K=[[120, 0, 100], [0, 120, 100], [0, 0, 1]], image_size=[200, 200],
            detections=[dict(class_name="person", confidence=.96, bbox_xyxy=[96, 98, 105, 116])])
        self.frame = dict(frame="scan", lidar=str(Path(temp.name)/"scan.bin"), timestamp_ns=1,
                          world_from_ego=np.eye(4), world_from_lidar=pose,
                          detector_from_lidar=pose, cameras=[camera])
        ground = [[x, y, -1.5, .8, 1] for x in np.linspace(11.5, 12.5, 12) for y in np.linspace(-.8, .8, 12)]
        cluster = [[12., y, z, .4, 1] for y in (-.14, -.04, .08, .14) for z in (-.4, -.6, -.9, -1.15)]
        self.points = np.asarray(ground + cluster, dtype="<f4")
        self.points.tofile(self.frame["lidar"])

    def detect(self, boxes):
        return recover(self.frame, boxes, self.frame["cameras"], [0., 0.])

    def test_reprojection_score_and_no_duplicates(self):
        result = self.detect([])
        self.assertEqual(len(result), 1)
        box = result[0]
        self.assertTrue(box["frustum"])
        self.assertAlmostEqual(box["confidence"], .96 * box["camera_evidence"][0]["iou"])
        self.assertEqual(self.detect(result), result)
        self.assertEqual(self.detect([dict(box, id="weak", confidence=.21)]), result)
        self.frame["cameras"][0]["detections"][0]["bbox_xyxy"] = [60, 98, 140, 116]
        self.assertFalse(self.detect([]))

    def test_ground_only_or_missing_camera_produces_no_box(self):
        self.points[:-16].tofile(self.frame["lidar"])
        self.assertFalse(self.detect([]))
        self.points[0, 0] = np.nan
        self.points.tofile(self.frame["lidar"])
        with self.assertRaises(ValueError):
            scan_points(self.frame)
        self.assertFalse(recover(self.frame, [], [], [0., 0.]))

    def test_camera_faults_cannot_reintroduce_missing_observations(self):
        for mode in ("lidar", "normal", "dropout", "yaw", "delay"):
            rows, totals = replay([self.frame], [[]], {"lidar": [[]]}, np.zeros(len(FEATURES)),
                                  ("front", 1, 1, 2., 180), mode, recovery=True)
            expected = int(mode == "normal")
            self.assertEqual(totals["recovered_boxes"], expected, mode)
            self.assertEqual(len(rows[0]["detected"]), expected, mode)
