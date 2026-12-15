import unittest

import numpy as np

from tools.camera_confirmation import associate, image_box, preview_index


class CameraConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.camera = dict(camera_id="CAM_FRONT", K=[[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                           image_size=[100, 100], T_camera_source=np.eye(4))
        self.person = dict(class_name="pedestrian", center=[0, 0, 11], size=[2, 2, 2],
                           orientation_xyzw=[0, 0, 0, 1], id="p")
        self.detection = dict(class_name="person", bbox_xyxy=[40, 40, 60, 60], confidence=.81)

    def test_projection_and_one_to_one_assignment(self):
        np.testing.assert_allclose(image_box(self.person, self.camera), [40, 40, 60, 60])
        other = dict(self.person, center=[.3, 0, 11])
        matches = associate([other, self.person], self.camera, [self.detection])
        self.assertEqual(list(matches), [1])
        self.assertAlmostEqual(matches[1]["iou"], 1.)

    def test_reject_behind_camera_wrong_class_or_insufficient_overlap(self):
        for center in ([0, 0, -10], [0, 0, 1], [1000, 0, 11]):
            self.assertIsNone(image_box(dict(self.person, center=center), self.camera))
        for bad in [dict(self.detection, class_name="car"), dict(self.detection, bbox_xyxy=[0, 0, 43, 43])]:
            self.assertFalse(associate([self.person], self.camera, [bad]))

    def test_preview_uses_front_matches_without_ground_truth(self):
        frames = [dict(frame="a"), dict(frame="b")]
        report = {"frames": {key: {"fusion": {"boxes": [self.person]}} for key in ("a", "b")}}
        matches = {"a": {"p": [{"camera": "CAM_BACK"}]}, "b": {"p": [{"camera": "CAM_FRONT"}]}}
        self.assertEqual(preview_index(frames, report, matches), 1)
