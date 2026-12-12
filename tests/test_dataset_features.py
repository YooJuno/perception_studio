"""Check original-grid learned matches and the geometry-worker boundary."""

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_data import View
from study_features import FeaturePairs, checked_pairs


def view(label, rgb):
    height, width = rgb.shape[:2]
    return View(label, label, 0, rgb, np.ones((height, width), np.float32),
                np.ones((height, width), bool), np.eye(3), np.eye(4), {}, None)


class FeatureContractTests(unittest.TestCase):
    def test_worker_coordinates_are_finite_unique_and_in_original_grid(self):
        source = view("a", np.zeros((80, 100, 3), np.uint8))
        row = {"keypoint_ids0": [2, 8], "points0": [[20, 30], [40, 50]], "points1": [[21, 32], [41, 52]]}
        self.assertEqual(len(checked_pairs(row, source, source)), 2)
        for field, value in (("points1", [[100, 32], [41, 52]]), ("points0", [[float("nan"), 0], [40, 50]]),
                             ("keypoint_ids0", [2, 2]), ("keypoint_ids0", [2, 1024])):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                checked_pairs({**row, field: value}, source, source)

    def test_original_cpu_models_match_translated_images_without_resized_coordinates(self):
        model = Path.home() / ".local/share/perception-studio/datasets/industrial/lightglue-superpoint"
        if not (model / "SOURCE.json").is_file():
            self.skipTest("Optional original SuperPoint/LightGlue model is not installed")
        random = np.random.default_rng(42)
        image = cv2.GaussianBlur(random.integers(0, 256, (240, 320, 3), dtype=np.uint8), (3, 3), 0)
        for index in range(50):
            x, y = random.integers([20, 20], [290, 210])
            cv2.putText(image, str(index), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 8], [0, 1, -4]]), (320, 240))
        first, second = view("original", image), view("shifted", shifted)
        first.mask[:10] = False; first.mask[-10:] = False
        first.mask[:, :10] = False; first.mask[:, -10:] = False
        with tempfile.TemporaryDirectory() as temporary:
            features = FeaturePairs([(first, second)], {"feature_method": "lightglue", "matcher_directory": str(model)}, Path(temporary))
            pairs = features.pair(first, second)
            self.assertGreater(len(pairs), 40)
            error = [np.linalg.norm(b - a - [8, -4]) for _, a, b in pairs]
            self.assertLess(float(np.median(error)), .75)
            self.assertEqual(features.provenance["device"], "cpu")
            self.assertEqual(len(features.provenance["revision"]), 40)


if __name__ == "__main__":
    unittest.main()
