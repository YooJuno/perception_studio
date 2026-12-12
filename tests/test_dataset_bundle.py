"""Check metric gauge and held-out tracks in camera/landmark optimization."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_data import View, transform
from study_bundle import bundle_adjustment


class DatasetBundleTests(unittest.TestCase):
    def test_camera_and_landmark_fit_keeps_metric_anchor_and_improves_held_out(self):
        random = np.random.default_rng(17)
        K = np.array([[300., 0, 250], [0, 300, 200], [0, 0, 1.]])
        candidates = random.uniform([-.18, -.14, 1.], [.18, .14, 1.4], (150, 3))
        pixels = candidates @ K.T
        pixels = pixels[:, :2] / pixels[:, 2, None]
        _, unique = np.unique(np.rint(pixels).astype(int), axis=0, return_index=True)
        points = candidates[np.sort(unique)[:100]]
        descriptors = np.eye(len(points), dtype=np.float32)
        views, observations, poses = [], [], []
        for camera, position in enumerate(([0, 0, 0], [.06, 0, 0], [.03, .05, 0])):
            pose = np.eye(4); pose[:3, 3] = position
            poses.append(pose)
            projection = transform(points, np.linalg.inv(pose)) @ K.T
            pixels = projection[:, :2] / projection[:, 2, None]
            observations.append(pixels)
            estimated = pose.copy()
            if camera: estimated[:3, 3] += [.0008, -.0006, .0003]
            depth = np.zeros((400, 500), np.float32)
            for (u, v), z in zip(pixels, points[:, 2]): depth[int(round(v)), int(round(u))] = z
            views.append(View(str(camera), str(camera), 0, np.zeros((400, 500, 3), np.uint8), depth,
                np.ones((400, 500), bool), K, estimated, {}, None))

        class Features:
            def __init__(self): self.count = 0
            def detectAndCompute(self, *_):
                pixels = observations[self.count]
                self.count += 1
                return [cv2.KeyPoint(float(x), float(y), 4) for x, y in pixels], descriptors.copy()

        with tempfile.TemporaryDirectory() as temporary, patch("study_bundle.cv2.SIFT_create", return_value=Features()):
            metrics, cloud, _ = bundle_adjustment(views, {}, Path(temporary))
            self.assertEqual(metrics["status"], "ready")
            self.assertGreaterEqual(metrics["held_out_tracks"], 4)
            self.assertLess(metrics["held_out_after_rmse_px"], metrics["held_out_before_rmse_px"] * .5)
            np.testing.assert_allclose(metrics["camera_poses"][0]["T_world_camera_optimized"], np.eye(4), atol=1e-12)
            for row, expected in zip(metrics["camera_poses"][1:], poses[1:]):
                np.testing.assert_allclose(row["T_world_camera_optimized"], expected, atol=5e-4)
            self.assertTrue(np.all((cloud[:, 2] > .9) & (cloud[:, 2] < 1.5)))

    def test_textureless_source_does_not_produce_a_fake_map(self):
        K = np.array([[100., 0, 16], [0, 100, 16], [0, 0, 1.]])
        view = View("blank", "a", 0, np.zeros((32, 32, 3), np.uint8), np.ones((32, 32), np.float32),
                    np.ones((32, 32), bool), K, np.eye(4), {}, None)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "No anchor image features"):
                bundle_adjustment([view, view], {}, Path(temporary))


if __name__ == "__main__":
    unittest.main()
