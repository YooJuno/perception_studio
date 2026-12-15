import unittest
from unittest.mock import Mock, patch
import numpy as np

from tools.surround_profile import selection, step, timing


class ProfileTests(unittest.TestCase):
    def test_fixed_scene_subset(self):
        rows = [dict(scene=str(i), frame=j) for j in range(4) for i in range(9, -1, -1)]
        groups = selection(rows)
        self.assertEqual(len(groups), 10)
        for i, g in enumerate(groups):
            self.assertEqual([f["frame"] for f in g], [0, 1, 2])
            self.assertTrue(all(f["scene"] == str(i) for f in g))
        with self.assertRaises(ValueError):
            selection(rows[:29])

    def test_recompute_detections_and_account_for_stages(self):
        cams = [dict(image="x", image_size=[2, 3], detections=["cached"]) for _ in range(6)]
        frame = dict(cameras=cams)
        det = Mock()
        det.predict.return_value = (["fresh"], {})
        tracker = Mock()
        tracker.step.return_value = [1]
        with patch("tools.surround_profile.np.fromfile"), patch(
            "tools.surround_profile.cv2.imdecode", return_value=np.zeros((3, 2, 3))
        ), patch("tools.surround_profile.load_scan"), patch(
            "tools.surround_profile.observations", return_value=[1, 2]
        ), patch("tools.surround_profile.perf_counter", side_effect=[0, 1, 4, 6, 7]):
            row, observations, tracks = step(frame, det, tracker, 0)
        self.assertEqual(det.predict.call_count, 6)
        self.assertTrue(all(c["detections"] == ["fresh"] for c in cams))
        self.assertEqual((observations, tracks), (2, 1))
        self.assertEqual(row, dict(read=1, detect=3, fuse=2, track=1, total=7))
        self.assertEqual(timing([row])["total"]["p50"], 7000)
