import unittest

import numpy as np

from tools.parking_motion import compare, summarize
from tools.parking_tracks import motion_prior


class ParkingMotionTests(unittest.TestCase):
    def test_turning_reverse_and_opposite_wheel_sign(self):
        start = dict(timestamp_ns=0, wheel=[-3.6] * 4, gyro_z=-0.5)
        end = dict(start, timestamp_ns=100_000_000)
        visual = motion_prior(start, end, 45)
        row = compare(start, end, visual, 45)
        np.testing.assert_allclose(row["visual"], [-1, -0.5])
        self.assertFalse(row["conflict"])
        forward = compare(dict(start, wheel=[3.6] * 4), dict(end, wheel=[3.6] * 4), visual, 45)
        self.assertTrue(forward["conflict"])
        stats = summarize([{}, dict(motion_check=row), dict(motion_check=forward)])
        self.assertEqual((stats["reverse"], stats["conflicts"], stats["moving"]), (1, 1, 2))
        self.assertAlmostEqual(stats["wheel_mps"]["median"], 1)

    def test_invalid_alignment_and_conflicting_sensors_are_not_zero_speed(self):
        before = dict(timestamp_ns=0, wheel=[2] * 4, gyro_z=None)
        after = dict(before, timestamp_ns=100_000_000, wheel=[-2] * 4)
        gap = compare(before, dict(after, timestamp_ns=250_000_000), np.eye(2, 3), 45)
        self.assertIsNone(gap["visual"])
        mixed = compare(before, after, np.eye(2, 3), 45)
        self.assertIsNone(mixed["wheel_mps"])
        stats = summarize([{}, dict(motion_check=gap), dict(motion_check=mixed)])
        self.assertEqual(stats["aligned"], 1)
        self.assertEqual(stats["moving"], 0)
        self.assertIsNone(stats["wheel_mps"]["median"])
        self.assertIsNone(stats["gyro_rad_s"]["p95"])
