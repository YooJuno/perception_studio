from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.background_recovery import RayGrid, reconstruct


class BackgroundRecoveryTests(unittest.TestCase):
    def test_later_measurements_change_scores_only(self):
        pose = np.array([0., 0., 0., 1., 0., 0., 0.])

        def scan(depth):
            return np.array([[depth, 0., 0.]]), pose, np.array([0])

        def trial(root, depth):
            anchor = (np.array([[4., 0., 0.], [0., 5., 0.]]), pose, np.array([1, 0]))
            recording = SimpleNamespace(parts=[scan(8.), scan(8.), anchor, scan(depth), scan(depth)],
                                        paths=[Path(f"{i}.pcd") for i in range(5)],
                                        identity=lambda i: {"scan": str(i)})
            result = reconstruct(recording, 2, [0, 1], [3, 4], np.array([[8., 0., 0.]]), root)
            return result["methods"]

        with TemporaryDirectory() as first, TemporaryDirectory() as other:
            confirmed = trial(Path(first), 8.)
            conflict = trial(Path(other), 11.)
            for method in ("history", "repeat", "dufomap"):
                self.assertEqual(confirmed[method]["recovered"], 1)
                self.assertEqual(conflict[method]["recovered"], 0)
                self.assertEqual(conflict[method]["contradicted"], 1)
                file = confirmed[method]["additions"]
                self.assertEqual((Path(first) / "2" / file).read_bytes(), (Path(other) / "2" / file).read_bytes())

    def test_nearer_static_return_and_missing_ray(self):
        grid = RayGrid(np.array([[3., 0., 0.], [4., 0., 0.]]),
                       np.array([0., 0., 0., 1., 0., 0., 0.]), np.array([False, True]))
        self.assertFalse(grid.shadows(np.array([[9., 0., 0.]])).any())
        self.assertFalse(grid.free(np.array([[0., 2., 0.]])).any())
