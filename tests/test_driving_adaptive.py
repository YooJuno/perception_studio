import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools import fusion_replay, fusion_routing
from tools.driving_adaptive import AdaptiveSceneTracker
from tools.fusion_scores import load_weights
from tools.fusion_tracker import mini_policy, transform_box
from test_fusion_replay import camera, car
from test_fusion_sweeps import person


def frame(index):
    pose = np.eye(4)
    pose[0, 3] = index * .5
    return dict(scene="moving", frame=str(index), timestamp_ns=1_000_000_000 + index * 500_000_000,
                world_from_lidar=pose, world_from_ego=pose)


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tracker = AdaptiveSceneTracker(json.loads(fusion_routing.WEIGHTS.read_text())["yolox_sha256"])
        self.points = np.array([[2., 3., 0.]], dtype="<f4")

    def test_moving_ego_and_bounded_world_history_without_images(self):
        for i in range(12):
            box, = self.tracker.update(frame(i), [car(16. - .5 * i)], [], [], None)
            if i == 0:
                identity = box["id"]
            self.assertEqual(box["id"], identity)
            self.assertAlmostEqual(box["ego_xy"][0], 16. - .5 * i)
            self.assertEqual(len(box["trail_ego"]), min(i + 1, 10))
            np.testing.assert_allclose(box["trail_ego"], [box["ego_xy"]] * len(box["trail_ego"]))
            self.assertEqual(box["position_covariance_ego"], box["position_covariance_world"])
            self.assertEqual(box["velocity_ego"] is None, i < 2)
        np.testing.assert_allclose(box["velocity_ego"], [0., 0.], atol=1e-8)
        for invalid in (frame(11), frame(10), dict(frame(12), scene="other")):
            with self.assertRaisesRegex(ValueError, "one ordered scene"):
                self.tracker.update(invalid, [], [], [], None)

    def test_mixed_sensor_clocks_match_the_ab_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = Path(directory) / "scan.bin"
            np.pad(self.points, ((0, 0), (0, 2))).tofile(scan)
            frames, boxes, actual = [], [], []
            with patch.object(self.tracker.tracker, "camera", wraps=self.tracker.tracker.camera) as observe:
                for i in range(7):
                    f = frame(i)
                    t = f["timestamp_ns"]
                    views = [camera(t + 30_000_000, "CAM_LEFT"), camera(t - 25_000_000)] if i != 4 else []
                    frames.append(dict(f, cameras=views, lidar=str(scan)))
                    boxes.append([car()] if i != 4 else [])
                    actual.append(self.tracker.update(f, boxes[-1], views, [v["detections"] for v in views], self.points))
                    if i == 1:
                        self.assertEqual([c.args[0]["timestamp_ns"] for c in observe.call_args_list],
                                         [975_000_000, 1_030_000_000, 1_475_000_000])
                        np.testing.assert_equal(observe.call_args_list[1].args[1], frames[0]["world_from_lidar"])
            expected, _ = fusion_replay.replay(frames, [[] for _ in frames], {"lidar": boxes}, load_weights(),
                                                ("all", 1, 1, 2., 150), "normal",
                                                mini_policy(clip_pedestrian_bearings=True, vehicle_elevation=True,
                                                            stationary_vehicle_recovery=True,
                                                            stationary_vehicle_consensus=True,
                                                            stationary_vehicle_occluded_return=True,
                                                            stationary_vehicle_time_history=True,
                                                            stationary_vehicle_ownership_guard=True,
                                                            stationary_vehicle_partial_support=True,
                                                            stationary_vehicle_weak_return=True,
                                                            stationary_vehicle_occlusion_confidence=True,
                                                            vehicle_surface_update=True, vehicle_surface_motion=True,
                                                            single_hit_vehicle_hold=True),
                                                recovery=True, routing=fusion_routing.load_router())
        self.assertTrue(self.tracker.provenance["clip_pedestrian_bearings"])
        self.assertTrue(self.tracker.provenance["vehicle_elevation"])
        self.assertIn("stationary_vehicle_sha256", self.tracker.provenance)
        self.assertTrue(self.tracker.provenance["stationary_vehicle_consensus"])
        self.assertTrue(self.tracker.provenance["stationary_vehicle_time_history"])
        self.assertTrue(self.tracker.provenance["stationary_vehicle_ownership_guard"])
        self.assertTrue(self.tracker.provenance["stationary_vehicle_partial_support"])
        self.assertTrue(self.tracker.provenance["stationary_vehicle_weak_return"])
        self.assertTrue(self.tracker.provenance["stationary_vehicle_occlusion_confidence"])
        self.assertTrue(actual[3][0]["camera_evidence"])
        self.assertTrue(actual[4][0]["coasting"])
        self.assertFalse(actual[4][0]["camera_evidence"])
        for f, objects, variant in zip(frames, actual, expected, strict=True):
            json.dumps(objects, allow_nan=False)
            observed = {"track-" + o["id"]: transform_box(o, f["world_from_lidar"]) for o in objects}
            self.assertEqual(set(observed), {o["id"] for o in variant["tracks"]})
            for reference in variant["tracks"]:
                np.testing.assert_allclose(observed[reference["id"]]["center"], reference["center"], atol=1e-9)

    def test_weak_pedestrian_detection_requires_the_recorded_track_and_matches_replay(self):
        tracker = AdaptiveSceneTracker(self.tracker.provenance["yolox_sha256"], offline=True, two_sweeps=True)
        frames = [dict(frame(i), cameras=[]) for i in range(5)]
        boxes = [[person(12., score)] for score in [.9, .85, .24, .9, .8]]
        for f, group in zip(frames, boxes):
            tracker.update(f, group, [], [], self.points)
        tracks, stats = tracker.refine(frames, lambda _: self.points)
        streams = {"lidar": boxes, "sweeps": [[] for _ in frames]}
        args = frames, [[] for _ in frames], streams, load_weights(), ("all", 1, 3, 2., 150)
        policy = mini_policy(pedestrian_motion=True)
        run, totals = fusion_replay.replay(*args, "normal", policy, offline=True)
        self.assertEqual(stats["temporal_detections"], 1)
        self.assertEqual(totals["temporal_detections"], 1)
        selected, = tracker.for_display(frames[2], tracks[2], self.points)
        observed, = run[2]["detected"]
        self.assertEqual(observed["temporal_support"], selected["temporal_support"])
        self.assertEqual(observed["temporal_track"], "track-" + selected["id"])
        self.assertEqual(observed["confidence"], .24)
        self.assertEqual(observed["center"], [13., 0., .7])
        self.assertEqual(observed["temporal_support"]["observations"], 4)
        live, _ = fusion_replay.replay(*args, "normal", policy)
        self.assertFalse(live[2]["detected"])
        self.assertEqual(live[2]["tracks"][0]["id"], observed["temporal_track"])

    def test_repeated_stationary_proposals_match_ab_only_in_two_scan_offline(self):
        tracker = AdaptiveSceneTracker(self.tracker.provenance["yolox_sha256"], offline=True, two_sweeps=True)
        frames, boxes = [], []
        for i in range(6):
            f = frame(i)
            view = dict(camera(f["timestamp_ns"]), detections=[])
            f["cameras"] = [view]
            frames.append(f)
            boxes.append([person(12. - .5*i, .25)])
            tracker.update(f, boxes[-1], [view], [[]], self.points)
        tracks, stats = tracker.refine(frames, lambda _: self.points)
        self.assertEqual(stats["pedestrian_gaps"]["added"], 0)
        streams = {"lidar": boxes, "sweeps": [[] for _ in frames]}
        args = frames, [[] for _ in frames], streams, load_weights(), ("all", 1, 3, 2., 150)
        policy = mini_policy(pedestrian_motion=True)
        rows, totals = fusion_replay.replay(*args, "normal", policy, offline=True)
        self.assertEqual(stats["static_candidates_rejected"], 3)
        self.assertEqual(totals["static_candidates_rejected"], 3)
        self.assertEqual([[b["id"] for b in group] for group in tracks],
                         [[b["id"] for b in row["tracks"]] for row in rows])
        self.assertEqual([len(row["detected"]) for row in rows], [1, 1, 1, 0, 0, 0])
        _, online = fusion_replay.replay(*args, "normal", mini_policy())
        self.assertNotIn("static_candidates_rejected", online)
        _, lidar = fusion_replay.replay(*args, "lidar", mini_policy(), offline=True)
        self.assertNotIn("static_candidates_rejected", lidar)

    def test_offline_waits_for_the_scene_and_never_reuses_a_forward_covariance(self):
        tracker = AdaptiveSceneTracker(self.tracker.provenance["yolox_sha256"], offline=True)
        frames = [frame(i) for i in range(4)]
        for i, f in enumerate(frames):
            self.assertIsNone(tracker.update(f, [car(12. + .5*i, .45 if i == 0 else .9)], [], [], self.points))
        tracks, stats = tracker.refine(frames)
        self.assertEqual(stats["backfilled"], 1)
        for i, (f, boxes) in enumerate(zip(frames, tracks, strict=True)):
            item, = tracker.for_display(f, boxes, self.points)
            self.assertAlmostEqual(item["center"][0], 12. + .5*i, delta=.1)
            self.assertNotIn("position_covariance_ego", item)
            self.assertNotIn("position_covariance_world", item)
            self.assertIn("ray_support", item)
            self.assertEqual(len(item["trail_ego"]), i + 1)
            self.assertEqual(item["id"], "1")
        with self.assertRaisesRegex(ValueError, "offline"):
            self.tracker.refine(frames)

    def test_camera_model_must_match_recovery_training(self):
        with self.assertRaisesRegex(ValueError, "camera and fusion models"):
            AdaptiveSceneTracker("different")
