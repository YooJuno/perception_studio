from copy import deepcopy
import unittest

import numpy as np

from tools import fusion_vehicle_shape as shape
from test_fusion_offline import vehicle


def sequence(xs):
    groups = [[dict(vehicle("a", x), velocity=[.25, 0.])] for x in xs]
    scans = [({"a": vehicle("raw", x)}, np.eye(4), []) for x in xs]
    return groups, scans


class VehicleShapeTests(unittest.TestCase):
    def test_view_alignment_keeps_near_face_and_has_bounded_shift(self):
        b = vehicle("a", 12.)
        size = np.array([4.4, 2.6, 1.8])
        xy = shape.adjusted_xy(b, size, np.zeros(3))
        self.assertAlmostEqual(xy[0] - size[0]*.5, b["center"][0] - b["size"][0]*.5)
        self.assertEqual(xy[1], 0.)
        np.testing.assert_allclose(shape.adjusted_xy(b, np.array([3., 1., 1.4]), np.zeros(3)), b["center"][:2])
        xy = shape.adjusted_xy(b, size, np.array([20., 0., 0.]))
        self.assertAlmostEqual(xy[0], 11.8)
        xy = shape.adjusted_xy(b, np.array([8., 4., 2.]), np.array([22., 10., 0.]))
        self.assertLessEqual(np.linalg.norm(xy - b["center"][:2]), .25001)

    def test_excludes_camera_priors_and_coasts_and_rejects_inconsistent_sizes(self):
        for key in ("frustum", "coasting"):
            groups, scans = sequence([12.] * 4)
            groups[2][0][key] = True
            baseline = deepcopy(groups)
            self.assertEqual(shape.refine(groups, scans)["tracks"], 0)
            self.assertEqual(groups, baseline)
        groups, scans = sequence([12.] * 6)
        for i in range(3):
            groups[i][0]["size"] = [8., 2., 1.5]
        self.assertEqual(shape.refine(groups, scans)["tracks"], 0)

    def test_prediction_has_no_measured_surface_to_anchor(self):
        groups, scans = sequence([12., 13., 14., 15., 16.])
        middle = groups[2][0]
        middle.update(coasting=True, size=[3., 1.6, 1.4])
        self.assertEqual(shape.refine(groups, scans)["tracks"], 1)
        self.assertEqual(middle["vehicle_shape"]["shift_m"], 0.)
        self.assertEqual(middle["center"][0], 14.)

    def test_stationary_estimate_uses_only_matching_measurements(self):
        groups, scans = sequence([12., 12.2, 11.9, 12.1, 12.])
        groups[3][0]["size"][0] = 4.5
        detected = [[vehicle("other", 8.), vehicle("raw", x[0]["center"][0])] for x in groups]
        stats = shape.refine(groups, scans, detected)
        self.assertEqual(stats, dict(tracks=1, stationary=1))
        for (item,), (other, raw) in zip(groups, detected, strict=True):
            self.assertTrue(item["vehicle_shape"]["stationary"])
            self.assertEqual(item["velocity"], [0., 0.])
            self.assertEqual(item["center"], groups[0][0]["center"])
            self.assertEqual(item["size"], raw["size"])
            self.assertEqual(raw["center"], item["center"])
            self.assertNotIn("vehicle_shape", other)

    def test_slow_departure_keeps_motion_and_one_outlier_cannot_dominate(self):
        groups, scans = sequence([11.5, 11.75, 12., 12.25, 12.5])
        groups[-1][0]["size"][0] = 7.
        stats = shape.refine(groups, scans)
        self.assertEqual(stats["stationary"], 0)
        for item, in groups:
            self.assertEqual(item["velocity"], [.25, 0.])
            self.assertLessEqual(item["size"][0], 4.4)
        self.assertGreater(groups[-1][0]["center"][0], groups[0][0]["center"][0])
