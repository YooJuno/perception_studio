import unittest

import numpy as np

from tools.camera_projection_cells import nearest_image_cells
from tools.parkocc_camera_projection import agreement, potentially_occluded
from tools.parking_parkocc import OCAM_FROM_CAMERA


class ParkOccCameraProjectionTest(unittest.TestCase):
    def test_closer_label_flags_only_returns_behind_it(self):
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = OCAM_FROM_CAMERA.T
        camera = dict(size=(48, 48), camera_from_lidar=extrinsic, row_col=(24, 24),
                      affine=(1., 0., 0.), inverse_polynomial=[1.])
        evidence = dict(xy=np.array([[24, 24], [24, 24], [2, 2]]), depth=np.array([2.2, 3.2, 3.2]))
        actual = potentially_occluded(evidence, camera, np.array([[0., 0., -2.]]))
        np.testing.assert_array_equal(actual, [False, True, False])

    def test_image_collision_keeps_only_the_nearest_return(self):
        points = np.array([[2, 3], [3, 2], [5, 3], [5, 7]])
        distances = np.array([8., 3., 5., 9.])
        np.testing.assert_array_equal(nearest_image_cells(points, distances, 12, 4), [1, 2, 3])

    def test_mask_disagreement_requires_two_nonzero_ids(self):
        views = np.array([[2, 2, 0, 7], [0, 2, 6, 8], [0, 1, 0, 7], [0, 0, 0, 0]], dtype=np.uint8)
        shared, differs = agreement(views)
        np.testing.assert_array_equal(shared, [False, True, False, True])
        np.testing.assert_array_equal(differs, [False, True, False, True])
