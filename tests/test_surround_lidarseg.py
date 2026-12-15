from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from tools.surround_lidarseg import cached_mask, compare, metrics


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.camera = dict(T_camera_source=np.eye(4), K=np.eye(3), image_size=[8, 2])
        self.mask = np.array([[0, 1, 11, 13, 4, 7, 0, 0]] * 2, dtype=np.uint8)
        self.points = np.array([[i, 0, 1] for i in range(8)], float)

    def test_categories_view_overlap_and_ignored_points(self):
        truth = np.array([24, 26, 2, 17, 28, 24, 0, 31])
        errors = []
        counts = compare(self.points, [self.camera] * 2, [self.mask, self.mask * 0], truth, errors=errors)
        self.assertEqual(counts[1].sum(), 0)
        self.assertEqual(counts[0].sum(), 6)
        self.assertEqual(counts[0].diagonal().tolist(), [1, 1, 2, 1])
        self.assertEqual(errors[0][0].tolist(), [[5, 0]])
        self.assertEqual(errors[0][1].tolist(), [0])
        self.assertEqual(errors[0][2].tolist(), [3])
        self.assertAlmostEqual(metrics(counts[0])["classes"][0]["iou"], 0.5)
        self.assertIsNone(metrics(counts[1])["classes"][2]["iou"])

    def test_closest_return_only_and_out_of_view(self):
        points = np.array([[0, 0, 2], [0, 0, 1], [0, 1, -1], [12, 0, 1]], float)
        counts = compare(points, [self.camera], [self.mask], np.array([26, 24, 26, 26]))
        self.assertEqual(counts.sum(), 1)
        self.assertEqual(counts[0, 0, 0], 1)

    def test_label_alignment_and_invalid_prediction(self):
        for mask, truth in [
            (self.mask, [24]),
            (self.mask, [32] * 8),
            (self.mask[:1], [24] * 8),
            (self.mask + 20, [24] * 8),
        ]:
            with self.assertRaises(ValueError):
                compare(self.points, [self.camera], [mask], np.asarray(truth))

    def test_reuse_mask_and_replace_invalid_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = Mock()
            engine.predict.return_value = self.mask, {"processing_ms": 10.0}
            image = np.zeros((2, 8, 3), np.uint8)
            for expected in [10.0, None]:
                mask, time = cached_mask(root, engine, image, b"image-1")
                np.testing.assert_array_equal(mask, self.mask)
                self.assertEqual(time, expected)
            next(root.glob("*.png")).write_bytes(b"")
            cached_mask(root, engine, image, b"image-1")
            cached_mask(root, engine, image, b"image-2")
            self.assertEqual(engine.predict.call_count, 3)
