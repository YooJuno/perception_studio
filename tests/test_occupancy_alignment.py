from types import SimpleNamespace
import unittest

import numpy as np

from tools import occupancy_alignment as motion, occupancy_coverage as coverage


def box(identity, x, y, yaw=0):
    return SimpleNamespace(instance_token=identity, category_name="vehicle.car",
                           translation=(x, y, 0.), size=(2., 4., 2.),
                           rotation=(np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)))


class ObjectAlignmentTests(unittest.TestCase):
    def test_rotation_translation_and_unmatched_points_preserve_the_scan(self):
        lidar = np.eye(4)
        lidar[:3, 3] = [10, 1, 0]
        scan = np.array([[1.5, 0, 0], [0, 1.5, 0], [6, 0, 0]], dtype=np.float32)
        first = motion.collect(scan, lidar, [box("car", 10, 1), box("gone", 16, 1)])
        last = motion.collect(scan[:0], lidar, [box("car", 14, 1, np.pi / 2)])
        result = motion.align(scan, lidar, first, last)
        np.testing.assert_allclose(result, [[4, 1.5, 0], [0, 1.5, 0], [6, 0, 0]], atol=1e-8)
        np.testing.assert_array_equal(scan[0], [1.5, 0, 0])

    def test_ambiguous_assignment_stays_fixed_and_duplicate_identity_fails(self):
        lidar = np.eye(4)
        scan = np.array([[1., 0., 0.]])
        first = motion.collect(scan, lidar, [box("a", 0, 0), box("b", 2, 0)])
        last = motion.collect(scan, lidar, [box("a", 5, 0), box("b", 7, 0)])
        np.testing.assert_array_equal(motion.align(scan, lidar, first, last), scan)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            motion.collect(scan, lidar, [box("a", 0, 0), box("a", 2, 0)])

    def test_motion_can_both_add_and_resolve_free_space_conflicts(self):
        labels = np.array([17, 17, 4, 18])
        before = np.array([True, False, True, False])
        after = ~before
        cleared, added = motion.changes(labels, 17, before, after)
        np.testing.assert_array_equal(cleared, [True, False, False, False])
        np.testing.assert_array_equal(added, [False, True, False, False])

    def test_detail_keeps_change_inside_view_at_grid_boundary(self):
        labels = np.full(coverage.SHAPE, coverage.FREE, dtype=np.uint8)
        empty = np.zeros(coverage.SHAPE, dtype=bool)
        before = empty.copy()
        before[199, 0, 0] = True
        image, crop = coverage.alignment_detail(labels, before, empty, before, empty)
        self.assertEqual(crop, [160, 0, 40])
        np.testing.assert_array_equal(image[40, 409, ::-1], coverage.CONFLICT)
        _, crop = coverage.alignment_detail(labels, empty, empty, empty, empty)
        self.assertIsNone(crop)
