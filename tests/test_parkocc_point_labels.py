import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.parkocc_point_labels import UNKNOWN, write_bundle


class ParkOccPointLabelsTest(unittest.TestCase):
    def test_bundle_preserves_points_and_separate_label_namespaces(self):
        xyzi = np.array([[-9.95, -9.95, -2.55, .2], [-9.85, -9.95, -2.55, .4],
                         [10., 0., -1., .8]], dtype=np.float32)
        voxels = np.array([[0, 0, 0, 2], [1, 0, 0, 0]])
        cameras = np.array([[8, 3, 0], [5, 0, 0]], dtype=np.uint8)
        projected = cameras > 0
        hidden = np.array([[True, False, False], [False, False, False]])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "points.npz"
            counts = write_bundle(path, xyzi, np.array([0, 3, 7]), voxels, cameras, projected, hidden,
                                  dict(cameras=["front", "back"], timestamp_ns=1000))
            self.assertEqual(counts, dict(file="points.npz", points=3, occupancy_labelled=1, camera_labelled=2))
            with np.load(path, allow_pickle=False) as result:
                np.testing.assert_array_equal(result["points_xyzi"], xyzi)
                np.testing.assert_array_equal(result["source_index"], [0, 3, 7])
                np.testing.assert_array_equal(result["occupancy_id"], [2, UNKNOWN, UNKNOWN])
                np.testing.assert_array_equal(result["camera_mask_id"], [[8, 5], [3, 0], [0, 0]])
                np.testing.assert_array_equal(result["camera_potential_occlusion"], hidden.T)
                metadata = json.loads(result["metadata_utf8"].tobytes())
                self.assertEqual(metadata["timestamp_ns"], 1000)
                self.assertEqual(metadata["unlabeled_occupancy_id"], UNKNOWN)
