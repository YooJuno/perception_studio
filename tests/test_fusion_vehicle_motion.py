from copy import deepcopy
import unittest

import numpy as np

from tools.fusion_vehicle_motion import estimate, refine
from test_fusion_offline import vehicle


def solve(times, xs, ys=None, scores=None):
    xy = np.column_stack([xs, np.zeros(len(xs)) if ys is None else ys])
    return estimate(np.array(times), xy, np.ones(len(xs)) if scores is None else np.array(scores), vehicle("a", 1.))


class VehicleMotionTests(unittest.TestCase):
    def test_constant_velocity_in_world_coordinates_and_reverse_travel(self):
        t = np.array([0., .39, .9, 1.55])
        for v in ((.18, .05), (-5., .14), (3.1, -2.5)):
            speed, error = solve(t, 1732.4 + v[0] * t, 544.8 + v[1] * t)
            np.testing.assert_allclose(speed, v, atol=1.e-8)
            self.assertLess(error, 1.e-8)

    def test_short_window_requires_fast_aligned_motion_and_two_strong_measurements(self):
        velocity, residual = solve([0., .5], [12., 10.])
        np.testing.assert_allclose(velocity, [-4., 0.])
        self.assertIsNone(residual)
        self.assertIsNone(solve([0., .5], [12., 12.4]))
        self.assertIsNone(solve([0., .5], [12., 12.], [10., 13.]))
        self.assertIsNone(solve([0., .5], [12., 10.], scores=[.25, .95]))
        self.assertIsNone(solve([0., .5], [12., 30.]))

    def test_accelerating_turn_preserves_lateral_motion(self):
        t = np.arange(-1.5, 1.51, .5)
        speed, _ = solve(t, 12. + 4. * t + .5 * t**2, -2. + .75 * t - .25 * t**2)
        np.testing.assert_allclose(speed, [4., .75], atol=.01)

    def test_damp_jitter_and_reject_inconsistent_or_sparse_observations(self):
        speed, error = solve([0., .5, 1., 1.5], [10., 10.5, 10.3, 9.9])
        self.assertLess(np.linalg.norm(speed), .08)
        self.assertGreater(error, .1)
        self.assertIsNone(solve([0., .5, 1.], [10., 19., 10.]))
        self.assertIsNone(solve([-1.3, 0., .5], [10., 11., 12.]))
        self.assertIsNone(solve([0., .1, .15], [10., 11., 12.]))
        self.assertIsNone(solve([0., 0., .5], [10., 11., 12.]))
        self.assertIsNone(solve([.1, .5, 1.], [10., 11., 12.]))

    def test_first_hit_matches_original_detection_after_id_join(self):
        frames = [dict(timestamp_ns=1_535_000_000_000_000_000 + i * 500_000_000) for i in range(4)]
        groups = [[dict(vehicle("a", 10. + i), input_id="b" if i else "a")] for i in range(4)]
        scans = [({"b" if i else "a": vehicle("measured", 10. + 2 * i)}, np.eye(4), []) for i in range(4)]
        detections = [[vehicle("other", 9.), vehicle("measured", 10. + 2 * i)] for i in range(4)]
        before = deepcopy(groups)
        result = refine(frames, groups, scans, detections)
        self.assertEqual(result, dict(corrected=4, pairs=0))
        for (b,), (src,), (other, measured) in zip(groups, before, detections, strict=True):
            np.testing.assert_allclose(b["velocity"], [4., 0.])
            self.assertEqual(b["vehicle_motion"]["observed"], 4)
            self.assertEqual(measured["velocity"], b["velocity"])
            self.assertEqual(b["center"], src["center"])
            self.assertEqual(b["confidence"], src["confidence"])
            self.assertNotIn("vehicle_motion", other)

    def test_never_promotes_frustum_predicted_or_stationary_velocity(self):
        frames = [dict(timestamp_ns=500_000_000 * i) for i in range(4)]
        groups = [[vehicle("a", 10. + 2. * i)] for i in range(4)]
        scans = [({"a": vehicle("raw", 10. + 2. * i)}, np.eye(4), []) for i in range(4)]
        groups[0][0]["vehicle_shape"] = {"stationary": True}
        scans[1][0]["a"]["frustum"] = True
        groups[2][0]["coasting"] = True
        before = deepcopy(groups)
        self.assertEqual(refine(frames, groups, scans)["corrected"], 0)
        self.assertEqual(groups, before)
