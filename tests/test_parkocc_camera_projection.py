import unittest

import numpy as np

from tools.parkocc_camera_projection import agreement, frontmost


class ParkOccCameraProjectionTest(unittest.TestCase):
    def test_image_collision_keeps_only_the_nearest_return(self):
        points = np.array([[2, 3], [3, 2], [5, 3], [5, 7]])
        distances = np.array([8., 3., 5., 9.])
        np.testing.assert_array_equal(frontmost(points, distances, 12), [1, 2, 3])

    def test_mask_disagreement_requires_two_nonzero_ids(self):
        views = np.array([[2, 2, 0, 7], [0, 2, 6, 8], [0, 1, 0, 7], [0, 0, 0, 0]], dtype=np.uint8)
        shared, differs = agreement(views)
        np.testing.assert_array_equal(shared, [False, True, False, True])
        np.testing.assert_array_equal(differs, [False, True, False, True])
