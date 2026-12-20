import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from tools import fusion_identity as identity
from tools.fusion_replay import camera_events
from tools.fusion_tracker import FusionTracker, TrackerPolicy


def person(name, x, confidence=.95):
    return dict(id=name, class_name="pedestrian", center=[x, 0., 0.], size=[.6, .6, 1.8],
                orientation_xyzw=[0., 0., 0., 1.], confidence=confidence)


def tracker():
    return FusionTracker(TrackerPolicy(appearance_recovery=True))


class AppearanceTests(unittest.TestCase):
    first = np.array([1., 0.])
    other = np.array([0., 1.])

    def introduce(self, t):
        return t.lidar(0, [person("a", 10.)], [], features={"a": self.first})[0]["id"]

    def test_reactivate_retired_identity_without_publishing_predictions(self):
        t = tracker()
        original = self.introduce(t)
        self.assertEqual(t.lidar(3_000_000_000, [], []), [])
        self.assertEqual(t.live, [])
        result = t.lidar(4_000_000_000, [person("b", 11.)], [], features={"b": self.first})
        self.assertEqual([box["id"] for box in result], [original])
        self.assertEqual(t.memory.recovered, 1)
        self.assertNotIn("features", json.dumps(result))
        self.assertFalse(result[0]["coasting"])

    def test_expiry_position_class_and_visibility_gates(self):
        for at, obs, features in [
            (5_000_000_001, person("b", 10.), {"b": self.first}),
            (3_000_000_000, person("b", 35.), {"b": self.first}),
            (3_000_000_000, dict(person("b", 11.), class_name="car"), {"b": self.first}),
            (3_000_000_000, person("b", 11.), {}),
            (3_000_000_000, person("b", 11.), {"b": self.other}),
        ]:
            with self.subTest(at=at, obs=obs):
                t = tracker()
                initial = self.introduce(t)
                boxes = t.lidar(at, [obs], [], features=features)
                self.assertNotEqual(boxes[0]["id"], initial)
                self.assertEqual(t.memory.recovered, 0)

    def test_motion_wins_and_weak_box_cannot_reactivate(self):
        t = tracker()
        original = self.introduce(t)
        t.lidar(2_000_000_000, [person("b", 11.)], [], features={"b": self.other})
        result = t.lidar(2_500_000_000, [person("c", 11.)], [], features={"c": self.first})
        self.assertNotEqual(result[0]["id"], original)
        self.assertEqual(t.lidar(4_500_000_000, [], [person("d", 11., .2)], features={"d": self.first}), [])
        self.assertEqual(t.memory.recovered, 0)

    def test_lookalikes_cannot_compete_for_one_old_identity_or_one_new_detection(self):
        for left, right in [(1, 2), (2, 1)]:
            t = tracker()
            earlier = [person(f"old{i}", 10. + i) for i in range(left)]
            later = [person(f"new{i}", 10. + i) for i in range(right)]
            t.lidar(0, earlier, [], features={b["id"]: self.first for b in earlier})
            boxes = t.lidar(3_000_000_000, later, [], features={b["id"]: self.first for b in later})
            self.assertEqual(len(boxes), right)
            self.assertEqual(t.memory.recovered, 0)

    def test_matching_uses_only_accepted_views_and_preserves_strong_priority(self):
        bounds = [84., 55., 116., 145.]
        camera = dict(camera_id="front", timestamp_ns=1, T_camera_source=[
            [0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
            K=[[500, 0, 100], [0, 500, 100], [0, 0, 1]], image_size=[200, 200],
            detections=[dict(class_name="person", confidence=.96, bbox_xyxy=bounds)],
            person_features={tuple(bounds): self.first})
        frame = dict(timestamp_ns=1, cameras=[camera])
        boxes = [person("weak", 10., .15), person("strong", 10.1)]
        self.assertEqual(list(identity.person_features(boxes, [camera])), ["strong"])
        for fault in ("dropout", "delay", "yaw"):
            views, _ = camera_events(frame, fault, "front", 2., 180)
            self.assertFalse(identity.person_features(boxes, views))

    def test_fixed_batch_shape_normalization_and_skipped_tiny_crops(self):
        net = MagicMock()
        net.forward.return_value = np.ones((16, 512), dtype=np.float32)
        with TemporaryDirectory() as root:
            image = Path(root) / "test.png"
            cv2.imwrite(str(image), np.full((100, 60, 3), [20, 30, 200], np.uint8))
            detections = [dict(class_name="person", bbox_xyxy=[i, 0, i+18, 55]) for i in range(17)]
            detections.append(dict(class_name="person", bbox_xyxy=[0, 0, 5, 8]))
            camera = dict(image=str(image), image_size=[60, 100], detections=detections)
            frames = [dict(cameras=[camera])]
            self.assertEqual(identity.prepare_appearance(frames, net), 17)
        self.assertEqual(net.forward.call_count, 2)
        blob, = net.setInput.call_args.args
        self.assertEqual(blob.shape, (16, 3, 256, 128))
        self.assertAlmostEqual(float(blob[0, 0, 0, 0]), (200/255. - .485) / .229, places=5)
        self.assertEqual(len(camera["person_features"]), 17)
        for vector in camera["person_features"].values():
            self.assertAlmostEqual(float(np.linalg.norm(vector)), 1., places=5)

    def test_unverified_model_is_never_loaded(self):
        with TemporaryDirectory() as root, patch.object(identity, "urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.geturl.return_value = identity.URL
            response.read.return_value = bytes(identity.MODEL_SIZE)
            with self.assertRaisesRegex(ValueError, "checksum"):
                identity.load_model(Path(root))
            self.assertFalse((Path(root) / identity.MODEL).exists())
