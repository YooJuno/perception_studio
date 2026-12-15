import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.inlier_overlap import compare, direction_difference, measure, pose, sample
from tools.inlier_workflow import coverage


class RevisitGeometryTests(unittest.TestCase):
    def test_stage_before_distance_and_tie_break(self):
        t = [n * 10**9 for n in range(7)]
        truth = {s: [x, 0, 0] for s, x in zip(t, [0, 2, 8, 35, 1, 1, 1])}
        pairs = []
        verification = {t[5]: {t[2]: False}, t[6]: {t[0]: False, t[2]: True}}
        baseline = coverage(t, truth, [], 0.5, 12, verification)
        result = coverage(t, truth, [], 0.5, 12, verification, diagnostics=pairs)
        self.assertEqual(baseline, result)
        self.assertEqual(
            pairs,
            [(0, t[4], "not_verified"), (t[2], t[5], "failed_verification"), (t[2], t[6], "below_threshold")],
        )

    def test_density_range_and_bidirectional_support(self):
        a = sample([[0, 0, 0], [3, 0, 0], [3.1, 0, 0], [50, 0, 0], [50.1, 0, 0], [np.nan, 0, 0]])
        self.assertEqual(len(a), 2)
        np.testing.assert_allclose(a[:, 0], [3.05, 50])
        reference = (np.eye(4), np.eye(4))
        r = compare(a, a[:1], reference, reference)
        self.assertEqual(r["overlap"], 0.75)
        self.assertIsNone(compare(a, np.empty((0, 3)), reference, reference)["overlap"])

    def test_pose_convention_clock_gap_and_heading_wrap(self):
        def endpoint(i):
            return dict(
                index=i,
                session_frame=i + 1,
                frame_id=str(i),
                timestamp_ns=10 * i,
                truth=[i, 0, 0, 0, 0, 0, 1],
                estimate=[3 * i, 0, 0, 0, 0, 0, 1],
            )

        pair = dict(anchor=endpoint(0), query=endpoint(1), stage="matched", crosses_gap=False)

        def read(i):
            return [[5 - i, 0, 0]]

        result = measure([pair], read)["rows"][0]
        self.assertEqual(result["overlap"], 1)
        self.assertEqual(result["odometry_error_m"], 2)
        self.assertEqual(result["reference_transform"][0][3], 1)
        pair["crosses_gap"] = True
        result = measure([pair], read)["rows"][0]
        self.assertIsNone(result["odometry_error_m"])
        self.assertIsNone(result["odometry_error_deg"])
        rotations = [
            pose([0, 0, 0, *Rotation.from_euler("z", angle, degrees=True).as_quat()]) for angle in (179, -179)
        ]
        self.assertAlmostEqual(direction_difference(*rotations), 2)
        with self.assertRaises(ValueError):
            pose([0] * 7)
