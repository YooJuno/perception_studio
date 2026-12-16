from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.parkocc_occupancy import COLORS, compare, read_labels
from tools.parkocc_ray_evidence import trace_voxels


class ParkOccOccupancyTests(unittest.TestCase):
    def test_voxel_rays_stop_at_return_or_grid_exit(self):
        points = [[1.6, 0., 0.], [0., 0., -3.], [-1.5, 1.5, 0.]]
        crossed, hits = trace_voxels(points, np.full(3, -2.), (4, 4, 4), 1.)
        self.assertEqual(set(map(tuple, np.argwhere(hits))), {(3, 2, 2), (0, 3, 2)})
        self.assertEqual(set(map(tuple, np.argwhere(crossed))), {(2, 2, 2), (2, 2, 1), (2, 2, 0), (1, 2, 2)})

    def test_registered_ray_uses_the_original_sensor_origin(self):
        crossed, hits = trace_voxels([[1.5, 0., 0.]], np.full(3, -2.), (4, 4, 4), 1., [-.75, 0., 0.])
        self.assertEqual(set(map(tuple, np.argwhere(hits))), {(3, 2, 2)})
        self.assertEqual(set(map(tuple, np.argwhere(crossed))), {(1, 2, 2), (2, 2, 2)})

    def test_shared_grid_and_coverage_for_stacked_obstacles(self):
        labels = np.array([[140, 65, 11, 1], [140, 65, 12, 1], [142, 65, 11, 2],
                           [145, 65, 11, 5], [136, 65, 6, 3], [152, 65, 27, 2]])
        raw = np.array([[4.05, -3.45, -1.05], [1.25, 4.75, -1.]])
        image, _, totals, by_class = compare(labels, raw, np.array([0., 0., -2.]), (.20, 1.65))
        np.testing.assert_array_equal(image[65, 199-140], COLORS[1])
        np.testing.assert_array_equal(image[65, 199-136], COLORS[3])
        self.assertEqual(totals, dict(annotated=3, same_cell=1, near=2, return_cells=2,
                                     returns_outside_annotation=1))
        self.assertEqual([row["near"] for row in by_class], [1, 1, 0])

    def test_invalid_voxel_cannot_be_converted_to_index(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "occupancy.npy"
            for label in ([200, 50, 10, 1], [48, 50, 10, 6], [48, 50.5, 10, 1]):
                np.save(path, [label])
                with self.assertRaisesRegex(ValueError, "Invalid ParkOcc occupancy voxels"):
                    read_labels(path)
