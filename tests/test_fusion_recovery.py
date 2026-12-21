import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.driving_frustum import classified_obstacles
from tools.fusion_recovery import recover, recover_with_ground, scan_points
from tools.fusion_replay import replay
from tools.fusion_scores import FEATURES
from tools import fusion_routing as routing
from tools.fusion_tracker import FusionTracker
from tools.train_fusion_routing import scene_samples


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
        self.frame = dict(scene="scene-0001", frame="scan", lidar=str(Path(temp.name)/"scan.bin"), timestamp_ns=1,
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

    def test_ground_recovery_preserves_existing_boxes_and_requires_classified_support(self):
        raw = self.points[:, :3]
        mask = np.concatenate([np.ones(len(raw) - 16, dtype=np.uint8), np.zeros(16, dtype=np.uint8)])
        obstacle, _, floor = classified_obstacles(raw, self.frame["detector_from_lidar"], mask)
        np.testing.assert_array_equal(obstacle, raw[-16:])
        np.testing.assert_array_equal(floor, np.zeros(16))
        weak = dict(self.detect([])[0], id="native-weak", confidence=.21)
        options = (self.frame, [weak], self.frame["cameras"], [0., 0.], raw)
        recovered = recover_with_ground(*options, mask, None)
        self.assertIs(recovered[0], weak)
        self.assertEqual(len(recovered), 2)
        self.assertTrue(recovered[1]["ground_recovered"])
        self.assertEqual(recovered[1]["class_name"], "pedestrian")
        mask[-16:] = 2
        self.assertEqual(recover_with_ground(*options, mask, None), [weak])
        with self.assertRaisesRegex(ValueError, "does not match"):
            classified_obstacles(raw, self.frame["detector_from_lidar"], mask[:-1])

    def test_camera_faults_cannot_reintroduce_missing_observations(self):
        for mode in ("lidar", "normal", "dropout", "yaw", "delay"):
            rows, totals = replay([self.frame], [[]], {"lidar": [[]]}, np.zeros(len(FEATURES)),
                                  ("front", 1, 1, 2., 180), mode, recovery=True)
            expected = int(mode == "normal")
            self.assertEqual(totals["recovered_boxes"], expected, mode)
            self.assertEqual(len(rows[0]["detected"]), expected, mode)

    def test_sparse_pass_requires_range_support_and_respects_unavailable_cameras(self):
        # Force an accepting router so hard geometric and sensor guards are tested independently.
        weights = np.zeros(len(routing.FEATURES))
        weights[0] = 20.
        camera = self.frame["cameras"][0]
        camera["detections"][0]["confidence"] = .55
        scan = np.vstack([self.points[:-16], self.points[-2:]])
        scan.tofile(self.frame["lidar"])
        self.assertFalse(self.detect([]))
        for mode in ("normal", "lidar", "dropout", "yaw", "delay"):
            rows, totals = replay([self.frame], [[]], {"lidar": [[]]}, np.zeros(len(FEATURES)),
                                  ("front", 1, 1, 2., 180), mode, recovery=True, routing=weights)
            expected = int(mode == "normal")
            self.assertEqual(totals["sparse_accepted"], expected, mode)
            self.assertEqual(totals["sparse_candidates"], expected, mode)
            self.assertEqual(len(rows[0]["detected"]), expected)
            self.assertFalse(rows[0]["tracks"])
            json.dumps(rows, allow_nan=False)
        scan[:-1].tofile(self.frame["lidar"])
        self.assertFalse(recover(self.frame, [], [camera], [0., 0.], router=routing.SparseRouter(weights)))

    def test_sparse_memory_expires_across_scene_or_time_boundaries(self):
        router = routing.SparseRouter(routing.load_router())
        camera = self.frame["cameras"][0]
        camera["detections"][0]["confidence"] = .55
        camera["detections"][0]["bbox_xyxy"] = [96, 98, 105, 116]
        router.weights[0] = 100.
        box = recover(self.frame, [], [camera], [0., 0.], router=router)[0]
        previous = routing.FEATURES.index("last_score")
        def describe(scene, stamp):
            frame = dict(self.frame, scene=scene, timestamp_ns=stamp)
            return router.describe(frame, [], [box], {"front": camera}, [0., 0.])[0][previous]
        self.assertGreater(describe("scene-0001", 500_000_001), 0.)
        self.assertEqual(describe("scene-0002", 1_000_000_001), 0.)
        self.assertEqual(describe("scene-0002", 2_100_000_001), 0.)
        self.assertEqual(describe("scene-0002", 2_100_000_001), 0.)

    def test_model_rejects_nontraining_scenes_and_broken_coefficients(self):
        with self.assertRaises(ValueError):
            scene_samples("scene-0103", [], [], [], None)
        path = Path(self.frame["lidar"]).with_suffix(".json")
        model = json.loads(routing.WEIGHTS.read_text())
        with self.assertRaises(ValueError):
            routing.load_router(provenance=dict(yolox_sha256="different",
                                                score_model_sha256=model["score_model_sha256"]))
        model["coefficients"].pop()
        path.write_text(json.dumps(model))
        with self.assertRaises(ValueError):
            routing.load_router(path)

    def test_sparse_box_cannot_take_an_id_from_a_normal_detection(self):
        tracker = FusionTracker()
        box = self.detect([])[0]
        first = tracker.lidar(0, [dict(box, confidence=.95)], [])[0]["id"]
        sparse = dict(box, sparse_probability=.98, confidence=.49, id="extra")
        moved = np.asarray(box["center"]) + [.4, .1, 0.]
        normal = dict(box, center=moved.tolist(), id="second", confidence=.95)
        result = tracker.lidar(500_000_000, [sparse, normal], [])
        self.assertEqual([b["id"] for b in result], [first])
        self.assertEqual(tracker.live[0].box["id"], "second")
