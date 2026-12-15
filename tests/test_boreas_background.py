from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.boreas_background import candidates, check, validation_indices
from tools.boreas_rays import TimedGrid, laser_poses


def grid(x, scan="2"):
    g = TimedGrid(
        np.array([[x, 0.0, 0.0]], np.float32), np.eye(4), np.array([0]), np.eye(3)[None], np.zeros((1, 3))
    )
    g.identity = {"scan": scan}
    return g


class BoreasBackgroundTests(unittest.TestCase):
    def test_motion_and_timing(self):
        data = struct.pack("<8sqqII", b"SCANTIME", 50, 100, 0, 100)
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 0, 3] = [-1.0, 0.0, 1.0]
        stamps = np.array([0, 100, 200])
        args = laser_poses(data, 2, stamps, poses)
        xyz = np.array([[10.5, 0.0, 0.0], [9.5, 0.0, 0.0]], np.float32)
        g = TimedGrid(xyz, poses[1], *args)
        np.testing.assert_allclose(g.world[:, 0], 10.0)
        self.assertFalse(g.free(g.world).any())
        for bad in (data[:-1], data[1:] + b"x", data[:-4] + struct.pack("<I", 160)):
            with self.assertRaises(ValueError):
                laser_poses(bad, 2, stamps, poses)

    def test_history_only_and_two_free_rays(self):
        anchor = grid(4.0)
        self.assertFalse(anchor.free(np.array([[0.0, 2.0, 0.0]])).any())
        self.assertEqual(len(anchor.hidden(np.array([[4.3, 0.0, 0.0], [41.0, 0.0, 0.0]]))[0]), 0)
        past = [grid(8.0), grid(8.0), grid(11.0)]
        self.assertEqual(len(candidates(anchor, past)["ray_checked"]), 1)
        filtered = candidates(anchor, past + [grid(11.0)])
        np.testing.assert_array_equal(filtered["ray_checked"], [[11.0, 0.0, 0.0]])
        self.assertEqual(len(filtered["repeat"]), 2)

    def test_validation_cannot_change_saved_candidates(self):
        anchor = grid(4.0)
        past = [grid(8.0), grid(8.0)]
        maps = candidates(anchor, past)
        with TemporaryDirectory() as a, TemporaryDirectory() as b:

            def trial(root, x):
                return check(Path(root), anchor, past, maps, [grid(x), grid(x)])["methods"]["ray_checked"]

            self.assertEqual(trial(a, 8.0)["confirmed"], 1)
            self.assertEqual(trial(b, 11.0)["contradicted"], 1)
            filename = "2/ray_checked-additions.pcd"
            self.assertEqual((Path(a) / filename).read_bytes(), (Path(b) / filename).read_bytes())
        with TemporaryDirectory() as folder:
            self.assertIsNone(check(Path(folder), anchor, past, maps, [grid(8.0), grid(11.0)]))

    def test_spatial_overlap_heading_and_coverage(self):
        poses = np.repeat(np.eye(4)[None], 20, axis=0)
        poses[:, 0, 3] = np.arange(20)
        route = SimpleNamespace(poses=poses, origins=poses[:, :3, 3], distance=np.arange(20))
        np.testing.assert_array_equal(validation_indices(route, poses[1])[0], [3, 5, 7, 9, 11])
        self.assertIsNone(validation_indices(route, poses[12]))
        self.assertIsNone(validation_indices(route, np.diag([-1, -1, 1, 1])))
        far = poses[1].copy()
        far[1, 3] = 2.0
        self.assertIsNone(validation_indices(route, far))
