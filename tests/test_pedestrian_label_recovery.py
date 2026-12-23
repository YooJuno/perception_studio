import unittest

import numpy as np

from tools.pedestrian_label_recovery import fit_velocity


class PedestrianLabelRecoveryTests(unittest.TestCase):
    def test_recovers_motion_from_linked_surface_centers(self):
        times = np.array([0., -.05, -.10, -.15])
        eastward = np.array([1.45, -.65])
        centers = [8., 3.] + times[:, None] * eastward
        np.testing.assert_allclose(fit_velocity(times, centers), eastward)

    def test_requires_enough_time_and_rejects_jumps_between_surfaces(self):
        self.assertIsNone(fit_velocity(np.array([0., -.02, -.04]), np.zeros((3, 2))))
        self.assertIsNone(fit_velocity(np.array([-.05, -.10, -.15]), np.zeros((3, 2))))
        self.assertIsNone(fit_velocity(np.array([0., -.05, -.10]), np.array([[0., 0.], [.5, -.3], [0., .3]])))

    def test_does_not_shift_an_observed_stable_surface(self):
        times = np.array([0., -.05, -.10, -.15])
        centers = np.array([[8., 3.], [8.02, 2.98], [7.99, 3.02], [8.03, 3.01]])
        np.testing.assert_array_equal(fit_velocity(times, centers), np.zeros(2))
